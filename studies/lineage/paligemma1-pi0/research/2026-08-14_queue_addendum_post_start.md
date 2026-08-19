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
(2026-08-14_xlerobot_ideation/). REFUTER per cell as in W0-3/M-9b. Cap 10 L40S-h. ADVANCED by item 40 (smolVLA
validation step, post M-V's shortlist result); this item keeps the broader roster
(OpenVLA/Octo) and the image-into-sink signature cell.

## Item 19 — THE CONFIRMATORY SEAL (the program's largest scientific debt)
No sink-program claim has EVER passed a sealed-data confirmation: HUMBOLDT and
DARWIN's ATLAS registers are discovery-grade by design, and the promised "successor
confirmatory spec on fresh data" for the mined patterns was never authored. Before any
paper/preprint: pick the 3-5 headline claims (existence+spikiness universality;
q_proj scoping; load-bearing; late formation; the Adam mechanism), freeze exact
decision rules, and confirm each on data/models the discovery never touched (held-out
FT clouds; a sixth family; fresh corpora). This is the predictive-leg bar
(house success criteria) and it is currently unmet program-wide.

**ADJUSTED TO THE TRUTH 2026-08-16 — the seal splits into two registers.**
(a) **MECHANISM claims** (the bedrock: Adam second-moment suppression, basis dependence,
release by rotation/scalarization, address predictability, self-cancelling valve) — seal
on held-out models/data as planned; the evidence trajectory supports them.
(b) **PAYLOAD claims** (load-bearing content, protocol/register cargo, sink-specific
function) — sealed ONLY after item 27 and the structured-control re-adjudication decide
which world we are in: cargo-everywhere / cargo-in-this-lineage-only / parking-lot.
Every payload claim is adjudicated against the STRUCTURED control (top-energy /
topsigma), never the Haar band alone — the rule the director and the executor converged
on independently. No payload claim ships in world-3 language dressed as world-1.
WORDING RULE ADDED 2026-08-17 (credit: external agent's "inheritance is arithmetic, not
selection"): within-family consensus over 24 fine-tunes is NOT 24 independent
confirmations — every fine-tune re-runs the same optimizer in the same basis on the same
base, so for mechanism claims n=24 is nearly n=1. The seal's universality claims count
FAMILIES (and optimizer/basis combinations), never fine-tunes, as their n.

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

---

# Items 22–80 (director sessions 2026-08-15/16; range grows as sections are appended)

Appended 2026-08-16. Sources: the row-side mining and K1 adjudication, the L17 boundary
discovery, the mechanistic synthesis (R3, two-source sink), the leverage review, the
subspace-as-interface brainstorm, and successors the MERCATOR executor named in its journal
but did not queue. Full provenance: `2026-08-14_director_mining_b1_rowside.md` (director
note, both worktrees) and `2026-08-15_mercator_journal_cont.md`. FIRST = cheap and
decisive; run before anything expensive.

## A. The boundary program (new: L17 avoided structure converges across matrices)

**22. [FIRST] Leave-one-out on the L17 gate/up agreement.** Recompute both L17 row Grams with
each of the 24 derivatives held out. Survives LOO → structural; one repo carries it →
contamination. Second discriminator already measured (director note): gate/up avoided
subspaces share 14/32 top coordinates, cos² 0.196 = 100x Haar at L17, exactly Haar at L6 —
must persist under LOO. CPU-only, re-streams the 24 deltas. RIDER (2026-08-16, item 75):
the SAME re-stream banks, at negligible extra cost, tr(G^2) + full-where-affordable
spectra for every wide-type cell — the effective-rank audit the extremes-only banking
made impossible. One re-stream, three purposes (LOO + wide ranks + per-delta effective
ranks for the near-kernel question). Read item 75's reframe first: the object under test
at L17 is concentrated-write structure, not "avoidance".

**23. [FIRST] The output-shadow test.** Compute the bottom singular subspace of the effective
output map (final-RMSNorm gains folded into lm_head; optionally the on-distribution Jacobian
E[∂logits/∂h_L17]); measure alignment with the shared L17 avoided subspace (residual side:
o_row/down_row merge, cos² 0.469; hidden side: pull back through down_proj). Match →
boundary avoidance is function-side geometry (the "gradient shadow"); Haar → shadow account
dead. Weights-only, CPU-minutes. Killer named in advance: cos² vs the shared subspace at
Haar level kills it.

**24. [FIRST, FREE] M-Q depth reread — a retrodiction on frozen data.** From
`results/mercator_mq2` atlas (banked before the boundary hypothesis existed): per-layer core
release under rotation. Two-source prediction: release strong at interior layers, weak at
L17 (function-side avoidance transforms covariantly; only basis-bound avoidance is released).
If release is depth-uniform, the two-source story loses its cleanest support.
PREMISE CORRECTED 2026-08-17 (COPERNICUS binding verification): the banked mq2 atlas
carries `layer=null` on ALL 397 rows — per-layer grad/motion were summed over modules
before banking (`mercator_mq2.py`), so the reread is NOT free. Re-chartered as
COPERNICUS CO-B3: per-layer delivery banking added to the harness (NEW code), one
unrotated+hadamard pair; the blind survives (prediction logged before the per-layer
field first exists). The [FIRST, FREE] tag no longer applies.

**25. The L0 input-boundary analogue.** L0 is the other anomalous end (read/write
dissociation 0/32, H3 position-spike inversion, H1 modality signature). Test the mirrored
account: embedding-geometry shadow at L0 (structure of embed_tokens + the multimodal
projector) vs L0's writer bank. Same instrument as 23.

**26. Census + seal hygiene (amends item 19).** Universality tables split interior vs
boundary cells — pooling depth averages two mechanisms. The confirmatory seal states its
headline claims per mechanism (interior/optimizer-made vs boundary/function-made), never per
"the sink".

## B. Mechanism completion

**27. [FIRST] FUNC ablation vs a top-energy structured control.** The load-bearing anchor
(+49 ppl at k=128 vs +2.1 matched-random) has NEVER been run against topenergy32. Five arms
watched top-energy controls absorb sink results; if it absorbs this one, "the parked
coordinates carry the load" demotes to "high-traffic coordinates carry the load". Cached
weights, one job. The single most important untested control in the interpretive stack.
URGENCY RAISED 2026-08-16: M-9b previewed this on foreign bases with their own re-census
banks — core32 ablation was near-INERT (Llama 1.0006x vs topsigma32 107.9x; gemma-2b
1.0034x) and core activation share sat BELOW chance on 2 of 3 bases. Caveats before
over-reading: k=32 not 128, foreign banks, different corpora. Item 27 on PG1 at k=128 is
still the decisive cell — but the prior has moved toward the deflationary null.

**28. [FIRST] The two-stage address predictor (M-8 successor; R3's killer).** Stage 1: filter
coordinates by activation energy (the shared address family). Stage 2: split sink from
highway by gradient sign-consistency / settling ratio σ²/μ². Must beat BOTH of M-8's scorers
(activation 0.416, gradient-composite 0.307) on sink-address overlap AND assign the highway
correctly. If consistency adds nothing over energy, R3's selection clause dies. Doubles as
the "contestedness map" instrument (per-coordinate what-training-fights-over diagnostic).

**29. MOVED 2026-08-16 → `2026-08-16_queue_vastai.md` item V2.** (Damage at released
motion + M-Q task-loss replication — merged into the vast.ai gauge ensemble.)

**30. MOVED 2026-08-16 → `2026-08-16_queue_vastai.md` item V4.** (The substrate that
grows massive activations — vast.ai budget, explicitly last. The six questions it unlocks
still execute in a later program, not on this budget.)

**31. Muon route closure (feeds item 21).** M-3 confirmed Hub-impossible with trustworthy
evidence (only censusable-size Muon bases have ≤10 derivatives; Kimi-K2 is 85x over limit).
The gauge-granularity law's remaining routes: (a) K3 weight-only anatomy (item 21, extra-
rigor clause), (b) own Muon pretrain on the item-30 substrate — predicted head-granular or
absent pinning vs Adam's coordinate pinning on the same substrate.
FOUND 2026-08-17 (credit: external agent's read of M-mine; verified from the banked atlas):
a fine-tune-side Muon cell ALREADY EXISTS — under Muon, core32 motion fraction 0.01412 vs
Haar band [0.01561, 0.01565]: NO core avoidance, battery nearly flat. One recipe, 120
steps, and the Muon trajectory was damaged (ppl 93.8, unconverged regime) — suggestive,
not clean. A converged-Muon fine-tune cell (own-lr, convergence-gated per M-D32's lesson)
is the cheap upgrade and now the fastest route to a first gauge-granularity verdict.

## C. Subspaces as interface (uncovered by any executed/planned arm; from the brainstorm)

**32. Probe stability/transfer matrix.** Train linear probes on BASE P_core h; evaluate
FROZEN on all 24 FT descendants (and down-lineage: PG1→π0), vs highway-projection, haar-32,
and full-stream controls. The version-stable-probe claim, now mechanism-backed (the address
is fixed because Adam fixes it). Extension of M-G's reader harness; inherits the
readout-validity gate (COMWRITE) and M-G's ceiling-ladder lesson (M-D48). Kill: transfer no
better than haar control's.

**33. The Dyck-2 decomposition (origin closure).** Re-run the original frozen-layer OOD
tasks (ntm/ harness) with heads reading sink-only / highway-only / complement-only / full
stream. Pre-register: sink-heads disproportionately strong on STRUCTURAL tasks (bracket
matching = protocol) vs semantic ones — the sink-as-protocol account's behavioral
prediction. Baselines recomputed via scripts/compute_baselines.py, cited by commit.

**34. Sink-keyed external memory.** Keys = P_core h (32-dim, 10x energy share, input-
addressable per W1-I, fine-tune-stable). Test: memory keyed on base survives host fine-
tuning vs full-stream-keyed memory. The NTM idea matured.

**35. Write-into-highway integration discipline.** Attach a module whose write path follows
the measured write column / highway; measure interference with subsequent fine-tuning vs a
naive attachment. Complement of durable-install (which writes into the sink); M-C2's
collision map is the diagnostic side.

## D. Lever tests (mechanism-native; the filter is "the mechanism does the work")

**36. v-seeding / optimizer-state freezing.** Seed Adam's second moment on a capability's
coordinates to make the optimizer protect it — freezing chosen at coordinate granularity
with zero forward cost and no penalty term. vs EWC-lite AND replay at matched cost (replay
is the honest incumbent — XLeRobot note). Kill: no better than replay. Denominator-side, so
M-A2's valve lesson (gradient-side self-cancels) does not apply.

**37. Family protection-list transfer.** Quantization protection list computed ONCE on the
base, applied to all 24 descendants; INT4 damage delta vs per-FT lists. If transfer holds
(address fixity predicts it), one list per family — including fine-tunes that don't exist
yet. Cheap: protection-list infra exists. PREMISE DAMAGED 2026-08-16 (M-7): on foreign 3B
bases at 4-bit, NO protection list beat doing nothing on Llama (all recoveries negative)
and random beat sink on Qwen (margins ~0.03% ppl); the composition mechanism is refuted
(shortfall 0.10 at ZERO list overlap on Qwen). The PG1 INT4 win may be family- or
setup-specific. REORDERED: first REPLICATE the PG1 win with none+random in the gate
(M-7's named successor lesson), and only then test transfer. Kill: PG1 win does not
reproduce against the none/random gate.

**38. Sink-matching auxiliary loss in real distillation (M-E2 successor).** M-E2's ordering
is real (residual 0.053 vs topenergy-control 0.133 at 1.8x the energy) but no objective
taught. Test as an AUXILIARY term beside logits distillation at matched budget. Also the
arm that adjudicates M-E2's anomaly under R3 (why is sink content anomalously learnable —
protocol predictability?). ADDED 2026-08-17 (credit: external agent): sink-activation
supervision is VOCABULARY-INDEPENDENT (32 floats per position, no logit space) — it can
cross tokenizer and architecture boundaries where logit distillation cannot. That is the
product differentiator; carry a cross-tokenizer cell if the aux-loss leg works.

## E. Executor-named successors, formalized into the queue

**39. W0-10 recipe forensics — UNPARKED.** M-D4's corrected criterion passes on FIVE bases
(gemma-2b, Llama-3.2-3B, Qwen2.5-3B, Mistral-7B-v0.3, gemma-7b). The minority-recipe
forensics question is live again on those bases (not PG1).

**40. smolVLA census — validation step (advances item 18).** M-V: smolvla_base has 192
shortlist derivatives (only 11 declare a recipe). Next: per-repo key-aligned shape
validation → if ≥12 survive, run the census → banks. The XLeRobot prerequisite and the
first VLA family cell in the universality table.

**41. M-G graded-signal successor.** Reader final-loss ordering (core 14.11 ≈ anti 14.53 <
topsigma 16.53 << haar 28.17) was post-unblind — pre-register it properly: is repair-fit
structured-vs-random or core-specific? `repair_reader_final_loss` is banked for exactly this.

**42. M-AB amplifier successors (the burn branch is dead).** The amplifier closed the full
2→4-shot gap through core32 alone (twins at zero). Successors: gain ceiling, task
generality beyond repeat-copy, and whether amplification transfers to real tasks. Stages
iii/iv (priming, adapter stacking) re-charter on the amplifier, not the burner. ADDED
2026-08-16 (leverage report): carry a SERVING-COST readout — accuracy per prompt token, and
tokens saved at matched accuracy — so a win is dollar-legible, not only accuracy-legible.

**43. M-6 overshoot.** The decoded r=128 model scores BETTER than the fine-tune it
reconstructs (gap −0.394) — the ladder can't price what it overshoots, and the overshoot
itself (reconstruction as regularization?) is its own question.

**44. M-12 position discriminator, on a substrate that can do it.** PG1 fails explicit-
position retrieval at floor (0.031), so position-vs-induction stays WAIVED. Re-run the
discriminator on a model with ≥0.15 headroom on BOTH arms (the corrected gate).

**45. pixelprose outlier.** M-C1's roster: pixelprose_vlm_caps_100k at sink_leak 0.0028 vs
the pack's 0.013–0.017, highway 0.175 — order of magnitude off on both. Re-run decides
artifact vs a genuinely different fine-tuning regime.

**46. Crystallization suite-specificity (M-2 successor).** W0-9's 80.9% crystallization is
pythia-1b-specific (1 of 12 cells; OLMo tops at 0.02–0.46, and pythia's crystallizing layer
is OLMo's worst). What does pythia-1b L0 do that OLMo does not — and what are the ontogeny
clocks timing on a suite that never crystallizes?

## F. Process gates before closeout

**47. The non-mechanical critic pass (different model).** `mercator_critic_packet.json`
awaits: right-refuter / right-control / double-counting audit. Gates propagation and any
public claim. Director's seat. **COMPLETE 2026-08-17** — run by a different model
(Opus-class agent); all six packet questions answered plus the six no-quantity C9 gates
(CORRECTED 2026-08-17, executor's reverse audit, director-verified: THREE VERDICTS ARE
DECIDED ON A BARE-FLAG GATE — M-A3 on `a3b_refuter_fires`, M-D5, M-E4 — each the sole
evidence gate, each banked with payload `ok` only. M-A3's is a conjunction, refuted =
NOT released_scalar AND NOT delivery_rises_with_eps, with neither leg stored; the
current job source now records rollup inputs, but the banked rows predate the fix and
are permanent. The numbers live in sibling rows of the same files; item 89(i) is the
fix. The earlier phrasing "quantified siblings carry them" was accurate for the files,
wrong as a clean bill for the verdicts). Director spot-verified 8 of 8 attempted
verdict-threatening claims from raw gates. Findings folded as items 86–89. Propagation
(D6) proceeds only after the draft absorbs item 88's errata.

**48. Standing rules reaffirmed in the seal design: no maximum travels without its
distribution** (the 0.69 lesson), and **every summary is recomputed from the artifact
before it is repeated** (the executor's tally correction and the director's two self-catches
this session are the same failure class: carelessness about summaries, not facts).

## G. Completeness sweep + in-sequence additions (2026-08-16): gaps closed (49-53), user-question item (54), moved stub (55)

**49. The lone L9 ultra-avoided direction (H4 follow-up, never queued).** The single bottom
eigenvector at L9 separated 4.4x from the rest of the spectrum — the most-avoided single
direction in the model, never individually examined. Characterize: leverage, overlap with
H3's first-position coordinates, activation energy, and now its row-side counterpart.
L9 recurs across programs (position decodability, peak core energy, read-column arrival).
CPU on banked artifacts. UPGRADED per section K: the charter widens from one
direction to "what is L9" — five instruments converge there (GESTALT shape content,
this lone direction, position-decodability peak, read-column arrival, the 7.6x
position-0 spike).

**50. Outlier-set drift vs fine-tuning intensity (S2 follow-up, never queued).** The
massive-activation set MOVES under fine-tuning while the sink stays fixed (k_proj overlap:
base 0.385 → refcoco 0.260, ordered by aggressiveness). Correlate per-model overlap drop vs
per-layer ||dW||; per-layer resolution. The dynamic dissociation between the two objects the
program keeps having to tell apart. CPU + existing artifacts.

**51. Carry-forward class — UPDATED 2026-08-16 after the M-D99 re-runs decided three of
these.** Now decided (no longer carried): **M-9b** (REFUTER-FIRED on addressability; core
near-inert vs structured controls — feeds item 27), **M-7** (gate not-fired but the
practical claim is dead vs none/random — feeds item 37's reorder), **M-C4**
(VOID-INSTRUMENT: constant profiles on Llama/Qwen + gemma-7b readout defect at ppl 1.85e7).
ALSO DECIDED 2026-08-17: **M-B1** (COMPLETE-NO-SINGLE-GATE; all 7 decoder types measured;
per-type record in `mercator_b1_types.json`, computed from banked gates — feeds item 82).
Still carried forward: **M-C4's successor** (fix the gemma-7b load; non-constant positive
control before any gate scores), **M-9a's two eigenvector universals** (cross-layer
verticality + published-outlier-index — unlock IF the re-census banked eigenvectors;
verify before assuming), **M-C9** (repair-at-large — blocked until any reader beats twins;
see item 41), and the executor's named successor question (structured-control adjudication
— absorbed into items 19/27).

**52. M-E3 KV-quant, integer-bulk re-run (M-D16's named fix).** Choose the protected count
so the matched bulk width lands on an integer (or charge fp16 dims as declared extra
budget), so routed-vs-uniform measures ROUTING rather than 3-vs-4-bit. The sink-image-vs-
top-magnitude contrast (2 of 3 contexts won) also gains power from the cleaner construction.
The KV-cache lever's decisive run.

**53. Row-side universality (K2 of the director note, made explicit).** The writer column
and row-side avoidance exist on PG1 only. One foreign base (Llama-3.2-3B rides the recensus
data) gets the row-Gram treatment: row avoidance per type, writer-column pinning, o/down
shared coordinates, L17 convergence. Also the free cell: does PG1's row sink absorb into the
same global rank-32 basis as the input sink (W1-R machinery, 0.523 input-side)?

**54. SGD motion decomposition in the core (user question 2026-08-16, never tested).**
Decompose SGD's realized core motion into PATH LENGTH vs NET DISPLACEMENT over step-resolved
checkpoints. Prediction under the veto account: core motion under SGD is substantially
diffusive (competing pulls partially cancel — net << path), while highway motion is directed
(net ≈ path). Adjudicates "the steps compete and cancel" as a measured statement, and
sharpens why Adam's up-front veto and SGD's noisy walk end at different places. Small run or
TENANT/M-A3 harness reuse if step deltas were banked.

**55. MOVED 2026-08-16 → `2026-08-16_queue_vastai.md` item V2.** (Attractor vs scar —
merged into the vast.ai gauge ensemble with the multiverse rider.)

## H. Scale awareness (user directive 2026-08-16: paradigms may shift with scale; track them)

**56. PARTIALLY MOVED 2026-08-16.** The GPU rungs (activation-side cells at 14B/32B/72B)
→ `2026-08-16_queue_vastai.md` item V1. The CPU half STAYS here: the pythia weight-space
ladder (70m→12B, same data/order; single-trajectory instruments) and the onset-boundary
bisection upward from the 4x256 toy. Deliverable unchanged: scaling curves per property;
sign flips are paradigm-shift alarms.

**57. PARTIALLY MOVED 2026-08-16.** Dials (a) batch size and (b) beta2
→ `2026-08-16_queue_vastai.md` item V3. Dials (c) data diversity / curriculum and
(d) optimizer granularity (items 21/31) STAY here — they belong to the substrate program.

**58. The paradigm registry (process; amends items 19/26).** Every sealed or public claim
carries its certified regime: scale band (today: 2-7B dense), optimizer family (Adam),
batch/β2 regime, architecture class (dense pre-MoE). The seal includes a claim x regime-axis
table with the UNTESTED cells visible. Standing rule: no claim travels outside its certified
regime without a measurement — the scale version of "never quote a baseline from prose".

## I. Productization and the public artifact (leverage report 2026-08-16)

**59. Productization track — demos, not experiments.** Engineering deliverables that turn
measured wins into runnable artifacts. Each is labeled DEMO, carries the incumbent rule
(never claim a win a tuned baseline was not given the chance to take), and states its
certified regime (item 58): (a) **protection-list tool** — one command: base in, family
protection list out; packaged with the family-transfer measurement (rides 37); (b) **the
fine-tune linter as a service** — M-C1's working harness behind one entry point: checkpoint
in, damage forecast + recipe class + leak profile out; (c) **provenance scan** —
fingerprint + lineage check against the M-C8 family tree, Hub-scale; the trust-and-safety
product; (d) **shot-compression serving demo** — the amplifier at inference with the
tokens-saved readout (rides 42); (e) **contestedness-map viewer** — per-coordinate
conflict maps from item 28's instrument, packaged as a training diagnostic. Ordering:
each demo ships only after its parent item lands.

**60. The public artifact — "the gradient sink atlas" (gated, now queued explicitly).**
The single public-facing artifact for frontier-AI entry. HARD GATES, in order: item 19 (the
confirmatory seal — no unsealed claim ships), item 47 (the non-mechanical critic pass),
item 58 (every claim regime-scoped). Spine ADJUSTED 2026-08-16: mechanism-first — *your optimizer's coordinate bookkeeping
carves a universal avoided subspace into every model; we predict its address before
training, switch its suppression on and off during training, and use its protection after
training* — each clause linked to its causal experiment (M-8; M-Q/M-A3; W1-L/M-4). The
"protocol layer" payload language appears ONLY in the world item 27 certifies. The
narrative frame is the self-correction arc itself: we found the object, fell for the
elegant interpretation, built the structured controls, and demolished our own favorite
hypothesis down to a clean causal mechanism — the scorecard of dead ideas ships IN the
artifact (the losses are the credibility). Format decision (paper + interactive atlas +
code/basis-cards release) is a director decision at assembly time.

## J. The joy wing (director sessions 2026-08-16; shock / awe / fascination value)

Funded from the curiosity reserve, without guilt: the empirical record says the "for joy"
line outperformed the tier-1 favorites last round (the amplifier and 32-number
distillation were both joy picks). Each item notes the free science it carries. Register:
DISCOVERY / demo. Already housed elsewhere: the multiverse tree (vast V2c), the
regeneration cut (vast V4 rider), the shadow-that-does-arithmetic staging (rides 33),
the model-that-cannot-learn demo (rides 36).

**61. The newborn tissue.** The output shadow at L17 receives almost no gradient — so
whatever initialization put there may NEVER have been sculpted. Test on OLMo: compare
shadow-subspace content at step 0 vs final checkpoint. If unchanged: every trained model
still carries untouched newborn tissue, recoverable from the trained weights. Pure CPU
archaeology; extends items 23/25. The one-sentence finding travels on its own.

**62. Biography of coordinate 1967.** The full life story of ONE number: rank-1 in the
writer column at L0 and L9, reader-adopted by mid-depth, its activation across languages
and corpora, its role per matrix, its formation in the ontogeny record, its inheritance
down the lineage. Nobody has written the history of a single coordinate. Item 49's
methodology, piloted on the most famous coordinate we have. CPU on banked artifacts.

**63. The exorcism, live.** Mid-training optimizer swap Adam→SGD→Adam with the sink's
motion drawn as a seismograph: the needle moves under SGD and goes quiet when Adam
returns. The program's whole thesis as one animated trace. Free science: item 54's
path-vs-displacement data falls out of the same run.

**64. The heartbeat + the theremin.** Sonify generation: sink channels as the drum (the
BOS spike is a literal pulse), highway as melody. Plus the live instrument: a slider that
amplifies/attenuates the sink DURING generation, streamed side-by-side with the clean
model. The joy wrapper of item 14 (clamped generation) — same runs, plus audio/UI.
Free science: an auditory anomaly detector.

**65. The skeleton time-lapse.** Sixty seconds of a model growing its bones from the
OLMo checkpoint record: induction heads ignite (~5k), traffic fills the coordinates
(~130k), the column crystallizes (~319k), writers first, readers after. Feeds item 60's
public artifact directly; the figure IS the ontogeny result.

**66. DeepDream of the skeleton.** Search for the input sentences that maximally ring
each sink channel (W1-I addressability made generative). Publish the gallery: the 32
sentences that vibrate the model's bones. Feature visualization for the protocol layer —
DeepDream's awe, on our object. Free science: a W1-I successor with named stimuli.

**67. The 32-wire mind tap.** A tiny model watches ONLY the 32 sink activations of the
2B model (64:1 compression of the stream) and predicts its next move, live, side by side.
M-E2's learnability result staged as telepathy. Free science: bits-through-core (item 15)
measured behaviorally.

**68. The ancestor's voice.** Amplify the INHERITED sink channels in pi0 while it
generates: does gemma-2b, two generations back, show through in a robot policy's tokens?
The amplifier machinery exists; all three generations are cached. Free science:
inheritance measured behaviorally, not just geometrically.

**69. Ask the model how it feels.** Clamp/amplify sink channels mid-conversation and ask
the model to describe its own state. Does self-report track the intervention? Nobody else
has a causal dial into the substrate to run introspection-validity against. Free science:
a genuine introspection result on our knob.

**70. The unremovable inscription.** Install a small core-aligned function (trigger →
response), publish the model, and challenge the community to erase it without breaking
the model — every Adam fine-tune they throw at it is our protection mechanism working.
Free science: community-scale adversarial erosion data. GATE: director + seal review
before anything is published (item 19 discipline applies to the claim it demonstrates).

**71. The generational telephone.** A chain of family models (gemma-2b → FTs → PG1 →
pi0) passing a message encoded only in inherited sink channels; a non-family model
breaks the chain. Free science: cross-model addressability (W1-I successor) measured as
channel capacity per generational hop.

**72. The Ship of Theseus.** Continuous fine-tuning for weeks while the veto protects an
ever-growing "self"; all content turns over, the keel is held. Does measurable identity
persist? Rides item 36's v-seeding at duration. The first run of Theseus's experiment
with an actual keel.

**73. The dissection table.** The umbrella exhibit: one interactive artifact where a real
3B model is rendered as anatomy — skeleton/bloodstream/flesh — scrubbable through
training time (65), audible (64), and operable (the amplifier slider). Assembles the
joy wing into item 60's public artifact. Vesalius for transformers.

## J2. Post-SHACKLETON audit additions (NOT joy items; filed here in arrival order)

**74. [FIRST, FREE] The gamma retrofit (SHACKLETON's confound, aimed at our own corpus).**
SHACKLETON found early-layer activation concentration on Qwen-14B was ~0.99
rank-correlated with RMSNorm's per-coordinate gain squared — a WEIGHT profile wearing an
activation-dynamics name. Our lineage's input-side activation cells (HUMBOLDT energy
shares, the 10x activation share, M-A4 traffic, M-8's activation-magnitude predictor)
read post-norm sites and were never gamma-corrected. Three cells, all free (byte-range
fetch of gamma vectors, banked artifacts): (a) correlate gemma-2b/PG1 gamma^2 top
coordinates with the sink coordinates and with every banked activation-share cell —
re-scope any gamma-dominated claim; (b) test gamma^2 ALONE as an address predictor
against M-8's two scorers — if it matches activation magnitude, the address becomes
readable from one tiny weight vector, no forward pass (P3 upgraded, frontier-portable);
(c) flag for item 30's substrate: instrument gamma from step one — M-10's "fixed gamma"
switch was the right idea on the wrong substrate; gamma may be where the crystallization
loop stores the address. Gamma-correction becomes a standard column on all future
activation cells (SHACKLETON already adopted it).
UPDATED after SHACKLETON E10 (2026-08-16): the correction has a MIRROR artifact —
dividing by gamma^2 manufactures spikes at tiny-gamma coordinates (91/96 and 124/128 of
corrected maxima sat on bottom-decile gamma, percentile ~2e-4; the "late-layer
relocation" died under the gamma-floor). So the retrofit runs with the FLOOR metric from
the start (exclude bottom-decile gamma, report both). NEW sub-question (d): the
near-zero gamma coordinates themselves — gamma ~ 0 means the layer's reader IGNORES that
residual coordinate. Are the sink coordinates tiny-gamma (present in stream, unread —
the pass-through account, consistent with M-12's under-reading) or large-gamma (read
hard) at each reader site? A per-site gamma profile OF the sink coordinates is free from
the same byte-range fetches and directly informs the payload worlds.

**75. [FIRST, FREE] The spectrum-shape audit (two load-bearing math catches, director
2026-08-16, verified on banked spectra).**
CATCH 1 — the avoidance ratio's null cannot fail: the bottom-k eigenspace's energy share
is <= k/m for ANY PSD matrix (the k smallest eigenvalues sit below the mean by
definition), so "ratio vs a null of 1.0" is one-sided-tautological — the house's named
failure mode, in our own core statistic. Every avoidance-ratio row is a SPECTRUM-DECAY
description, not evidence of avoidance per se. What carries real content: relative
comparisons across types/layers/models (as spectrum-shape differences), coordinate
pinning vs twins, convergence overlaps, and the causal cells — all properly nulled and
unaffected. ACTION: re-label avoidance-ratio claims program-wide (M-B1 journal phrasing,
universality-table columns); any future bottom-share claim needs a matched-spectrum null.
CATCH 2 — the L17 "deep avoidance" is substantially the complement of extreme write
CONCENTRATION: eigenvalue participation ratio of down_proj row Grams collapses with
depth 929 -> 503 -> 273 -> **54** (L0->L9->L16->L17; full rank throughout, no kernel).
At L17 the 24 fine-tunes' writes live in ~54 effective dimensions (top-54 = 47% energy,
68x decay inside), so tiny bottom shares follow arithmetically. The boundary phenomenon
is a TOP-side concentration story; the gate/up four-decimal agreement gains a candidate
mechanical route (shared backprop-span concentration through the funnel). Items 22-25
reframe accordingly; the LOO (22) and shadow test (23) remain the discriminators and the
shadow object is now cleaner: the funnel's illumination is concentrated, the "avoided"
subspace is the unlit complement. Mitigation recorded: the L17 bottom-32 block spans a
3x eigenvalue range — not degenerate — so the banked pinning is numerically determined.
STANDING RULE: every future Gram cell banks effective rank (tr^2/tr(G^2); O(n^2), no
eigendecomposition needed) — the wide-type cells cannot be audited retroactively because
only extremes were banked, and that gap is now named.
CATCH 3 (source-level, same audit): M-1's frozen refuter (`k_proj ratio CI covers 1.0`,
mercator_w0_census.py:167) is practically unfireable — it fires only for a near-isotropic
delta ensemble. The MHA verdict survives on the banked RELATIVE contrast (MHA k 0.107 ≈
q 0.090 vs MQA k ~1e-4); the MQA near-zero cells get an effective-rank asterisk (bounded
per-delta rank can under-span the 2048 column space). The input-side census banked FULL
eigenvalue vectors (W0-3__lam__*), so its effective-rank audit — including the MQA
asterisk cells — is FREE and part of this item. TESSERA c3's registered range expectation
(0.13-0.26) is the counter-example that shows the fix: pair every one-sided ratio clause
with a pre-registered range.
AUDIT EXECUTED 2026-08-16 (input-side census, from banked W0-3 eigenvalue vectors,
gemma-2b + Llama-3.2, 64 cells): effective rank (PR) is **58-155 of 2048-3072
everywhere** — median per type: gemma q 58, k 58, v 107, o 88; Llama q 126, k 129,
v 107, o 155; full numerical rank in every cell (no kernel). CONSEQUENCES: (a) catch 1
is now MEASURED program-wide — every input-side avoidance-ratio column is a deep-decay
statistic (bottom-32 of a ~PR-58 spectrum is dust for any orientation); (b) the L17
collapse (PR 54) is the extreme of a GENERAL property: the consensus write space of 24
fine-tunes is ~60-150 dimensional everywhere — a stronger form of the W1-D universal-
basis result, and the reason leak laws and shared bases work; (c) the MQA k/v "0.0001"
cells are not pure rank artifacts (PR similar across types) but the M-1 asterisk stands;
(d) the sink's REAL non-trivial content sharpens: the bottom-32 lives in a ~1900-dim
near-floor, yet comes out coordinate-pinned, run-stable, and inherited — the floor has
genuine coordinate-aligned fine structure. QUORUM's 18.6% single-run agreement is the
expected behavior of a near-floor under subset changes — retrodiction strengthened.

## K. The puzzle sweep (director 2026-08-16; old programs x the new mechanism)

**76. [FREE] The QUORUM retrodiction, quantified.** Single-run suppressed subspaces did
not reproduce (18.6% at r=20) — under the contested-gradient mechanism this is PREDICTED
(a noise-defined object cannot be estimated from one run). Measure agreement vs number
of pooled runs against a noise model; the near-floor result (item 75's PR audit) makes
the prediction sharper. Banked artifacts only. If agreement does NOT improve with
pooling at the predicted rate, the selection-rule account takes damage.

**77. [FREE] The PRAGNANZ-L17 check.** PRAGNANZ logged a rank-32 endpoint anomaly from a
different instrument, months before the boundary program. Compare its banked endpoint
object against the shared L17 concentrated-write structure. Match = an independent
pre-registration of the boundary discovery we did not know we had.

**78. The entanglement revival (top pick of the sweep).** XGEN-FPERP found install and
forgetting ENTANGLED (R-ANTI, generation-shared) — it closed the separable-reuse
program. New hypothesis: the entanglement is OPTIMIZER-MADE (install and forgetting
gradients share contested coordinates, and Adam's per-coordinate denominator couples
them). Test: repeat the install under ScalarDenomAdam and under SGD (M-A3 machinery,
verbatim). If install/forget separate, a buried program revives. Kill: entanglement
unchanged under both rules.

**79. The birthdate of borrowed geometry.** Induction heads finish by ~0.6% of
pretraining (M-12b). Test: freeze OLMo checkpoints from step ~12k as the Dyck-2
substrate (ntm/ harness; baselines via scripts/compute_baselines.py). If early
checkpoints already lend geometry, the origin program and the ontogeny clocks close
into one loop, and "what a frozen layer lends" gets a birthdate. Ladder over
checkpoint age = the lending curve.

**80. PLENUM's survival question, retried with the linter's features.** PLENUM's U3
residual is OPEN (survival unpredicted). M-C1's feature set (highway profile + leak)
predicts damage 1.6x better than no model. Aim the working feature set at the old open
question; leave-one-out; null = predict-the-mean (M-C2's lesson: the null gate is
mandatory).

Also from the sweep, recorded as amendments rather than new items: W15
(forgetting-in-COMPLEMENT) and the June sink-order verdict (position damage =
concentration, not BOS-specific) enter the three-worlds adjudication file as prior
evidence; item 49 upgrades from "one direction" to "what is L9" (five instruments
converge there); "closure without capability" (GraftLM + M-E2) is a named law candidate
for the successor spec; the recipe cluster (LACUNA + SAV-C + M-C1 + M-C8) is recognized
as the never-lost product thread. The standing checklist question on every new claim:
"what is the second object under this name?"

**81. [CHEAP] W1-M's missing matched-random control + the inert-bytes claim (credit:
external agent's gap-spot).** W1-M measured that removing the highway-projected part of an
update returns the model toward baseline while 51-58% of the update's norm remains — "most
of a fine-tune's bytes are inert" is a direct compression product IF the control holds:
remove a MATCHED-RANDOM projection of equal norm and show the skill survives. That control
was never run and is not elsewhere in this queue. One job, cached deltas. Kill: random
removal at equal norm damages the skill comparably (then the inertness was norm-accounting,
not structure). Also fold the M-B5 eval-composition caveat into the curriculum follow-up
(item 57 remainder, dial c): the quality-late win must be read against an eval whose
composition is fixed and disclosed — part of the gap may be recency, not capability.

## L. Post-MERCATOR closeout landings (director review 2026-08-17; MERCATOR complete —
## 48 arms, verdict tally recomputed by script from the completion report, ledger dense 1–106)

**82. The per-type row-side account (M-B1 successor; the type split IS the result).**
M-B1's final record (threshold 0.8, frozen SAME_OBJECT rule; `mercator_b1_types.json`,
computed from banked gates): gate_proj −0.0052, k_proj −0.1620, q_proj +0.4407, up_proj
+0.4572, o_proj +0.5769 all DISTINCT; v_proj +0.9484 and down_proj +0.9773 NOT distinct —
their delta row side is the input spectrum re-read. Hypothesis-to-kill: the row side
re-reads the input spectrum exactly where the backward path inserts no elementwise
nonlinearity between the layer input and the update's row factor (v_proj, down_proj);
q/k decouple through the softmax Jacobian, gate/up through the SiLU gate. NAMED KILLER,
stated in advance: **o_proj is also a linear-path type and sits at only +0.577** — the
account must explain o_proj or die. Discriminating measurement: o_proj's input is the
attention-weighted mix of v outputs, so compute the MIXED-input census and re-correlate;
if the corrected o_proj rises to the v/down band the account survives, if it stays in the
q/up band the account is dead. Sharpens item 53 (foreign-base row-Gram treatment goes
per-type from the start). Standing lesson banked with item 48: the arm-level pooled ρ
(−0.6425) disagreed in SIGN with three of the four types it pooled — mixed-type rank
pooling is structurally Simpson's-prone; per-type is the reporting unit. MANDATORY
INSTRUMENT (director catch 4, mining note 2026-08-16): the statistic is pulled toward +1
by construction (per-delta row/column Grams share spectra; consensus breaks the identity
only via cross-delta basis mixing), so every cell — including the V2 pre-registration
below — is read against a SAME-SPECTRUM RANDOM-BASIS null (24 random-basis deltas with
the measured per-delta spectra), not against zero. The five types that ESCAPE the pull
are the phenomenon as much as the two that follow it. THIN-REVIEW NOTE (executor,
2026-08-17, accepted): M-B1 is the thinnest-reviewed arm in the program — its
instrument changed hours before closeout (scoped gate names) and it has had exactly one
reviewer (the director verified all seven per-type values from raw gates; the
different-model critic did not open the b1 prefixes). Bounds in hand: the executor
swept the M-D105 tie class exhaustively (14 gate names repeat within a prefix; exactly
one disagreed, M-B1 itself — no other arm has a dict-order-drawn verdict), and the
planted-rowspace positive control passed. The V2 replication under the same-spectrum
null is the required second look before this result travels beyond the queue.

**FORWARD PRE-REGISTRATION (director, 2026-08-17, logged before SHACKLETON V2's
gauge-ensemble deltas exist):** on V2's fresh-seed PG1 fine-tunes, the per-type
row-vs-input Spearman reproduces MERCATOR's split — v_proj and down_proj are the only
types ≥ 0.8, and gate_proj remains lowest in magnitude. Death branch: any third type
crosses 0.8, or v/down fall below it → the linear-path account dies and the split
re-opens as recipe-dependent (MERCATOR measured one lineage's 24-delta consensus).

**83. Robotics charter (D7/E6) — DIRECTOR-DECISION carry-forward, made explicit.**
MERCATOR's coverage table left the robotics charter as a post-program director decision
(not an arm). The decision: whether the π0/VLA thread becomes a chartered program or
stays census-only (items 18, 40, 59–60 are its current form). Default if undecided at
the next spec freeze: census-only. Recorded here so the coverage row cannot vanish.

**84. W1-T ladder (E5) — PARKED carry-forward, made explicit.** Stays PARKED; unlock =
the leak-corrected update-projection is built (named optional sub-arm of M-A3). Enters
the next spec's coverage map as PARKED-with-unlock, per the carry-forward rule.

**85. Closeout paper-cuts (director artifact audit 2026-08-17; register-level, ZERO
verdict changes; all three verified from artifacts).** (a) The completion report's
provenance `dirty_files[0]` reads `"tudies/…"` — a leading character lost by a
status-prefix strip; same string-handling class as M-D99; fix the report generator
before it runs again. (b) `mercator_runbook_status.json` records step 9 `done: true`
while the critic packet's own note records the non-mechanical half as a different
model's outstanding job — the boolean overstates; the packet note is the record.
(c) M-B1's completion entry lists `mercator_b1d5` twice under `artifacts` and lists the
live evidence prefixes (b1d5, b1dup) under `superseded` — field-semantics drift;
`mercator_b1_types.json` is the artifact of record for the per-type result.

## M. Critic-pass landings (different-model pass 2026-08-17; director spot-verified
## 8/8 attempted claims from raw gates before filing)

**86. The bedrock, counted once — plus its named confound (the pass's largest finding).**
M-Q stage 2 and M-A3 stage 2 are ONE causal finding with two legs, not two independent
confirmations: same base SHA, same recipe scalars, same eight banks, same readout to the
digit (`delivery_ratio` recomputed on both). Rotation makes per-coordinate v̂
approximately uniform; the scalar denominator makes it exactly uniform — two
implementations of one removal. Both legs survive the step-size discipline (core rises
12.6×/27.7× while all seven other banks FALL) — the finding stands, stated once. NEW
NAMED CONFOUND, unseparated by the battery: optimizer degradation — across the five
gauges, core delivery rank-correlates with final ppl at Spearman 0.9 (unrotated 0.181 @
22.98 → hadamard 2.278 @ 24.52), and the scalar arm is the worst ppl in its ladder.
The mechanism itself predicts this correlation (uniformizing v̂ costs preconditioning),
so it does not discriminate; only a control does. QUEUED KILL: a matched-degradation arm
— match hadamard's ppl cost WITHOUT touching the denominator (lr scale or gradient
noise); mechanism predicts no core release, degradation account predicts release. Prior
evidence already cutting against pure degradation (connect, not proof): TENANT's
convergence-gated SGD still moved the core 16–22×, and SHACKLETON V2a released motion
with BETTER task loss (2.570 vs 2.741) — though V2a's ppl leg (25.16 vs 22.97) still
aligns with the confound. Also file: M-10/M-11 are consequences pre-registered FROM the
frame result (expectations logged 35–41 min after mq2/a3s2 artifacts), not independent
confirmations. Feeds items 19 (seal counts the bedrock once) and 27.

**87. The extremes pattern (critic's cross-arm find; no single arm claims it).** In four
of five independent readouts, anti32 matches or beats core32: SAE drift share (d2d:
anti 0.2127 vs core 0.1818), copy-ablation damage (m12c: 0.4375 vs 0.3594), foreign
ablation (9b3 Llama: topsigma 107.9×, anti 9.5×, core 1.0006×), per-language CV (b7:
0.00637 vs 0.00456). Counterexample: M-E2 (sink32 beats topenergy32 at equal width).
Successor question: is "the core" the lesser member of "the consensus-spectrum
extremes," with its Haar margin riding on where activation energy lives? MANDATE
(WIDENED 2026-08-17, executor's reverse audit): item 27's adjudication carries anti32
AND the sigma twins (topsigma32/bottomsigma32) in every cell — on the foreign-ablation
row the structured control topsigma32 is the row maximum at 107.9×, 11× above anti32's
9.5×, and the two answer different questions (top of the consensus Gram vs top of the
base singular spectrum; the house structured-control rule is about the latter). CAUTION
for anyone re-pulling M-9b numbers: the sigma twins exist only because of the M-D101
fix — any M-9b artifact predating it carries a 6-bank battery that silently omits the
largest number in the row.

**88. Verdict-register errata (frozen verdicts STAND as recorded — no post-unblind
swaps; both readings recorded per contract; each verified from the named artifact).**
(a) M-C2: its own M-D83 rule says null-wins → VOID-INSTRUMENT (mae_no_model 0.004725
beats both models; margin over rival 0.14% with LOO-optimistic flagged); recorded
REFUTER-DID-NOT-FIRE. Either reading kills the linter's practical claim. (b) M-D3: own
result outcome = COVERAGE-IMPOSSIBLE (44/45 repos discovered, zero with candidate
logs); recorded REFUTER-FIRED; the same pivot WAS applied to M-G — inconsistent
application, not a rule dispute. (c) M-V: sole evidence is the roster-precondition
gate; the refuter (sink absent where roster supports census) was never measured — and
the roster PASSING means the census is now unblocked (item 40). (d) M-A5: deciding gate
cannot fail (supervised core share 0.00707 sits 2.15× BELOW its own twin band
[0.01521, 0.01601], so everything "differs"); the honest sibling gate: flow_matching
differs (barely), reinforce does not, and flow moves MORE core motion than supervised —
opposite of the pre-logged direction. Highest-value expectation-machinery row of the
pass. (e) M-11: premise gate ok=False on the byte-identical payload the deciding gate
passes (sgd/adam participation 1.158, declared non-spiky). (f) M-B6: a REAL NULL
(p 0.19–0.40, class-independent) recorded VOID — hides a negative, inflates the VOID
count. (g) M-4: report's evidence gate absent from the deciding prefix (m4d holds three
other gates; the erosion fit is VOID "0 of 8 fittable" and the survives-gate is
sign-blind: code −0.74 vs wikitext +0.71 both score "survives"). (h) Evidence-block
contamination: M-12 cites a journal-voided readout (position floor 2/64, M-D19); M-A4's
failing structured-control gate (timing shared with top-energy, gap inside one grid
unit; topenergy traffic 2.95× core) and M-D2's low-side per-unit-energy reading (core
3.83 vs twin band [7.25, 7.27] — core carries LESS drift per unit energy, direction
opposite the pre-log) are absent from the report rows that cite those arms. (i) M-B5:
final_loss is the training objective and quality_early is bit-identical to reference —
the curriculum comparison measures proximity of the last training window to the eval;
folds into item 57's caveat. (j) M-AB: the amplifier twin band [0, 0.0104] is one item
wide at n=96 (burn leg's band is 25–40× wider); successor: rebuild the band the burn
leg's way before the amplifier number travels. (k) M-1: in the only true-MHA family
(gemma-7b) k/q avoidance = 1.19 vs 1566× in MQA gemma-2b — "q_proj-scoped" may be a
KV-WIDTH statement; touches ERLANGEN's scoping. (l) W2 substrate: one gate voids four
arms (B2/B3/B4/B6 share one byte-identical measurement — one fact, four tally rows),
and the 5× spike detector has no planted-sink positive control at d_model=256 (plant
one before any W2 successor scores — mirrors item 82's planted-rowspace control).
(m) ADDED 2026-08-17 (executor's reverse audit; director-verified from
`mercator_m7b/gates.json`): M-7 belongs in this register twice. First, the frozen gate
compares sink-list vs outlier-list only, while the full battery inverts the story: on
Llama, protecting NOTHING beats every list (none 11.8558 < sink 11.8571 < outlier
11.8605 < random 11.8665); on Qwen, RANDOM wins (12.0427 < outlier 12.0464 < sink
12.0487 < none 12.0568). Recorded REFUTER-DID-NOT-FIRE — same class as (a). Second,
the arm's own proposed mechanism is refuted by its own data: the composition shortfall
was predicted to come from list overlap, but Qwen's lists are disjoint at every layer
(overlap 0.0000) and show the LARGER shortfall (0.1016 vs Llama's 0.0900) — the
shortfall/overlap ratio is undefined. Item 37's reorder already assumed the practical
death; this entry records the register facts behind it.

**89. Report-generator rules (process; feeds the next spec's pack).** (i) The
completion report's evidence block carries EVERY gate of the deciding prefix with its
ok flag — the critic found journals consistently under-claim while the single-gate
report layer is where failing premises, voided readouts, and losing controls vanish.
(ii) When a journal voids a readout, the banked gates.json gets an outcome stamp in the
same commit (M-12c carried none). (iii) Every gate that compares to a band names the
band's construction on the row (M-AB's two legs built bands 25–40× apart). (iv) A
COVERAGE-IMPOSSIBLE pivot named in a refuter is applied by the tally script, not by
hand (M-D3 vs M-G divergence).

## N. SHACKLETON closeout review landings (director + different-model critic, 2026-08-18;
## full record: `2026-08-18_shackleton_closeout_review.md`; every number artifact-derived)

**90. [FIRST, ~$0.15] The energy-matched ablation arm at 14B — the decisive specificity
check.** Same 98 frozen windows, same image, ONE added arm: `energymatched32` = 32 random
coordinates whose summed q_proj_in energy matches core32's measured share per layer (sums
already banked in `shackleton_topenergy_14b.npz`); bank PER-WINDOW nll (supplies the CI
E22 flagged). Decides whether "band LIVE at 14B" is a core statement or an energy
statement: core32's leverage sits ON the top-energy coordinates (29–63x Haar at mid/late
layers; argmax IS the #1 energy coordinate at L24/L47) and core damages 0.42x haar PER
UNIT energy. Kill: energymatched32 reproduces core's +0.150 → the band is not specific;
three claims fall together (LIVE band, 63x census specificity, V4 formation). Riders,
free: (a) bank the critic's V4 re-score vs the sign-randomized magnitude-matched null as
an errata artifact; (b) per-layer act trackers in v2b_continuation before any extension.
NOTE: same instrument family as COPERNICUS CO-A1's energy-matched cells — build once,
share the construction, state equivalence (the two programs' "topenergy" are independent
implementations of one one-hot construction; never pool without the equivalence note).

**91. V4 errata — the fired spike criterion is a construction artifact; 88(l) enforced.**
Magnitude-matched nulls fire 8/8 where the real substrate sits inside/below its own null
band (0.369 in [0.349,0.425] @900; 0.416 vs [0.660,0.709] @3000); the bottom-32
eigenvectors localize on the smallest-norm delta columns. "Fires at 4x256" carries an
errata row: NOT evidence of sink formation pending a planted-sink positive control AND a
magnitude-matched null (88(l) bound this arm and was skipped at $0.01). Onset "900 steps"
retracted (a >=3-snapshot code guard; fires at 600 with 2). `stop_on_fire` bug: rungs 2–4
never ran. The banked checkpoints remain the deliverable. STANDING RULE (extends 88(l)):
every coordinate-localization claim from a consensus-Gram bottom band carries a
magnitude-matched null beside the Haar null — Haar cannot license localization on
matrices with non-uniform column norms. Applies retroactively as an asterisk to the 14B
census 63x (16/48 layers at leverage 0.998+, Haar-only null) until item 90's rider runs.

**92. V2b horizon extension + the transient-lever re-scope (pre-registered NOW, before
any extension data exists).** (a) PRE-REGISTRATION: extending fold+rotate training to
>=3000 steps, `fresh_bottom32_motion_share` reaches the established-sink level (~0.013)
by ~2,900 steps (log-log slope −0.685 from banked rows) → SLOW RE-FORMATION at new
coordinates; death branch: it plateaus >=2x above that level → the scar reading
strengthens decisively. Instrument preconditions: per-layer act trackers (the two banked
outlier trackers are bit-identical constants pinned to the rotated frozen embedding at
L0 — the branch-(ii) discriminator never worked) and the horizon-matched delivery
denominator (verdict survived that correction; the 1.6–2.9 swings were denominator
noise). (b) BOTH-READINGS ROW banked beside V2a: at step 1200 the rotated task-loss
advantage is GONE (mean delta +0.016, 2/3 hadamard seeds worse than at step 120) and
rotated wikitext ppl is +37% vs +2.8% unrotated; V2a's own frozen rule at 1200 yields
NOT-REPLICATES. The de-sinking product re-scopes to a TRANSIENT/early-phase lever
pending capability evals; no durable-advantage language ships. Also: V2b@120 does not
reproduce V2a's run (E15's "deterministic re-entry" fails); V2c rider remains
undelivered and unmined.

**93. Census-n errata + hygiene.** Realized per-cell n_full_ft = 10–11, never the
pre-registered >=12 (spec §2 names <12 COVERAGE-IMPOSSIBLE) — the 14B census cells carry
a below-gate asterisk until re-run or the gate is amended with both readings; roster-n
(12) and realized-n are different objects, reported separately from now on. complement32
was pre-logged and never run in V1(a) (V3 disclosed the same omission; V1(a) did not).
Ledger fixes: anchor delta −0.09741 (not −0.094); the E19 rental accounting (five 72B
rentals, $1.410); gates.json for r_v3/r_v4; 19/20 spend rows left `open` against §9.4.

**94. The 72B pos0 RELOCATION (banked, unreported discovery; item-48 violation in the
closeout).** "pos0 ~ 0–0.2x at 72B" was the per-site MEDIAN range; the artifact maximum
is 108x uniform at gate_proj_in L1 (90.5x at o_proj_in L1) — the largest first-token
concentration in the program, RELOCATED from the last layer (argmax at 7B/14B/32B) to
layer 1 at 72B. New question, discovery register: is early-layer first-token
concentration a large-scale regime marker? Cheap: the atlases are banked; one
cross-check on a second family rides any future large-rung rental.

**95. V3 unmined signals (free, banked).** (a) Delivery falls as gradient noise falls,
ONLY in structured banks (core −17.1%, topsigma −9.7%, anti −5.6%; haar flat) — the
OPPOSITE sign to the noise-powered account; n=1 per rung; two more seeds price the
triple. (b) Layer 0 carries 370,688 dead elementwise entries at every batch size
(L1–L17: zero) — the dead-coordinate mechanism behind item 91's confound, already
tracked by the program's own instrument. (c) anti32 delivers at ~0.4x (sub-random) in
the same rows — the extremes are BOTH below random in delivery share on this substrate.

## O. COPERNICUS W-0/W-F review landings (director + different-model critic, 2026-08-18;
## full record: `2026-08-18_copernicus_wf_review.md`; program OPEN — these amend its queue)

**96. [FIRST, FREE] CO-A2 dual-reading re-score + the discarded-evidence promotion.**
The MECHANISM-CLEAN token was produced by a scoring-band change committed 3 minutes
after the same scorer returned COVERAGE-IMPOSSIBLE on identical data (score2 20:47Z ->
c6bfe7c2 20:49Z -> score3 20:50Z; the frozen quantile band was genuinely defective —
it excluded its own calibration seeds — but the flip was undisclosed). Actions, no new
GPU: (a) re-score under BOTH band constructions; bank the flip; verdict of record =
both readings (frozen: COVERAGE-IMPOSSIBLE; repaired-disclosed: MECHANISM-CLEAN) with
the robustness annex (LOO-arm, pooled-27, noise-extrapolation — all hold); (b) promote
noise:1.7e-1's three seeds (ppl 20.68-20.90 STRADDLING hadamard's 20.64, S_net -3.66
to -3.70, zero release on an independent dose mechanism) from "context" to primary
evidence via a pre-registered successor rule; (c) strike the slope sentence (p=0.66;
path-leg opposite sign); (d) relabel a2ext "independent replication" -> determinism
check. SEAL RULE: the bedrock's confound-kill enters item 19a ONLY as the dual reading.

**97. [FIRST, ~1 CPU job] The profile-matched null over four banked cells.** B2/B4's
shadow MATCH, B1's half-split (44.2x), and F10's verticality all rest on Haar/uniform
nulls while their operands are magnitude-selected in a shared frame — the SHACKLETON-V4
class (item 91's standing rule, unapplied); simulated scale heterogeneity alone
reproduces 56x where B2 shows 14.5x, and the B2/B4 "rotation twin" is provably Haar
relabeled (spectrum computed, never used; the unit test asserts the degeneracy).
Run `conserved_core_probes.energy_matched_subspace`-style profile-matched draws against
all four banked objects (verified two-directional: reproduces a pure magnitude
confound, fails to reproduce a genuine address identity). B2/B4 verdicts read
UNADJUDICATED until this lands. Kill both ways named: matched band swallows the effect
-> the shadow account dies as magnitude structure; effect clears -> first real
adjudication.

**98. CO-A1r instrument v0.9 (three defects, all the director's).** (a) precision
bound becomes RELATIVE (half-width <= 10% of |dNLL|, absolute floor 0.02 nats) — the
absolute 0.10-nat bound invalidated cells BECAUSE effects were large, driving decisive
k 128->4 and tripping c* (overlap is monotone in k: 0.230@128 -> 0.549@2); (b) stage-2
cells regenerate AT the decisive k (the banked run adjudicated k=4 with k=128 cells,
one of them MEASUREMENT-INVALID — honestly flagged, wrongly tabled); (c) TRAFFIC's
below-band state is NAMED (core-minus-topenergy at or below its matched band = the
traffic-consistent state). THE OBJECT for the re-run: the k-profile of the residual —
core-minus-topenergy fires at k=8 (+0.309 one-sided, twice-replicated) and sits BELOW
its band at k=128 (-0.045): width-8-load-bearing, width-128-sub-random. Item 27's
decisive instrument is this profile, not one k.

**99. Boundary-tier instrument repairs.** (a) B1's planted control re-calibrated to
cos-squared effect size (the trace-share plant moved the statistic 0.5%; a carrier at
the observed effect WOULD have been caught -> instrument (i) is UNTESTED and the
single-repo contamination question is UNANSWERED — reopened, not answered-negative);
(b) B6 re-run: correct OLMo standard-gain convention (the Gemma 1+w offset was applied
cross-family — new standing check: gamma convention asserted per family), a REACHABLE
prediction (step-0 of a 0-token checkpoint is Haar by construction; compare
mid-training frames from the 267 banked revisions), verdict meanwhile VOID-INSTRUMENT
(and the ledger's REFUTER-FIRED gloss corrected to the artifact's CHANGED);
(c) B4 re-charter: lm_head is TIED to embed_tokens on PG1 — B4's banked cell is
bit-identical to B2's unfolded cell (one subspace, two names; f_perp class); a real L0
arm needs the multimodal projector or is folded into B2.

**100. F-tier relabels + re-freezes (all free).** F5 -> UNDERPOWERED (its CI equals
its shuffle band; n_models=2; no VOID branch existed — one-sided-threshold class) and
the estimand re-freezes on within-(model,type) strata (the pooled x-axis is 88.6%
matrix-size; the disclosed counter-signal collapses under stratification; Simpson:
pooled +0.002 vs within -0.162). F6: alpha-sensitivity row banked (verdict flips by
ridge alpha in {1,30}); WORSE-THAN-MEAN kept ONLY as a both-readings row beside the
frozen rule's literal BEATS; honest scope = 11 features on 24 units overfit. F10:
published band corrected 46-225x -> ~17-69x (overlap coefficient divided by a Jaccard
chance); both orderings are spike-count artifacts; Qwen cell (22 spikes, 21/36 pairs
undefined) demoted; the critic's FREE cross-base control (unrelated same-width models
share ZERO spike coordinates, 0.0x/0.5x chance) is BANKED as the arm's real positive.

**101. X1b gate correction.** X1a's 331 survivors span 126 owners (observabot 41;
checkpoint-siblings uncapped; merged-LoRA rank traps unscreenable at metadata tier).
X1b runs only after one-repo-per-owner dedup + step-sibling collapse (the X2 rule the
same executor wrote the same day) and its census-n gate counts INDEPENDENT units.

**102. Process pack (feeds v0.9 and every successor).** Report discovery by convention
(glob results/<prefix>/out/*.json), never a filename allowlist (root cause of
banked=6-vs-21, the false-negative ledger_disagreements, and B2/B4/B6 escaping every
check); rederive re-derives ACCEPTANCE REGIONS from raw rows, never the scorer's
stored booleans (it was structurally blind to item 96's flip); superseded registry
automated from S3 listing; frozen-token enforcement at bank time (B6/F6/B1 tokens);
scoring-construction changes AUTO-BANK both readings whenever old and new disagree
(the mechanical no-rule-swap guard); expectations + gates.json + register tag
mandatory for every verdict-bearing job (7 prefixes ship bare); figures for A1r/A2n;
`copernicus_stamp.py` reproduces the item-85(a) "tudies/" strip — fix the PATTERN
(shared stamp module), not the instance; BH-FDR either executed per §7 or its omission
disclosed per artifact.

**Known director debts NOT queued as experiments** (mining, not runs): B1's raw per-token
series (9.9 GiB) and autocorrelation vectors remain unmined; the 81 HUMBOLDT figures remain
unviewed; the half-life taxonomy remains unbanked. Listed so their absence from the items
above is a decision, not an oversight.
