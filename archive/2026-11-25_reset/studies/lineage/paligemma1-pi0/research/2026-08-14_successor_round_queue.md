# Successor-round queue (seed for the next spec; captured 2026-08-14)

> Status: PRE-SPEC queue, user-directed. Not frozen. The next spec is authored from this
> file via the research-spec skill AFTER the DARWIN stage-1 critic pass folds.
> Terminology: "gradient sink" = the phenomenon (16x gradient in, ~0.2x motion out);
> "core32" = the specific measured banks.

## User-directed items (verbatim intent, 2026-08-14)

1. **MQA prediction — k_proj in non-MQA families.** Hypothesis-to-kill: the sink's
   q_proj concentration comes from multi-query attention asymmetry (many query heads,
   one key head; attention-sink coupling is query-side-heavy). Prediction: in a
   non-MQA model, k_proj shows the effect too. Test: read the existing Llama census
   banks (grouped-query — check config per model; pick a true MHA base if needed).
   ~Free: banks already on S3. REFUTER: k_proj bottom subspace at chance avoidance in
   a no-MQA family kills the MQA story.
2. **Ontogeny replication — more families before any "law".** W0-9's late
   crystallization (80.9%, OLMo-2-1B, 4 cells) is ONE suite. Replicate on Pythia
   (multiple sizes/seeds) + any other public checkpoint suite. REFUTER: crystallization
   fraction varies wildly across families -> "forms late" is not a law, just an OLMo fact.
3. **Muon natural experiment.** Open-weight Muon-trained models exist. Mechanism
   predicts their sinks are weak/absent (no per-coordinate second moment). Build the
   consensus banks from that family's fine-tune zoo (or checkpoint deltas if no zoo)
   and measure avoidance + spikiness. Cheap, sharp, nobody has run it. REFUTER for
   TENANT-universality: a Muon-trained base showing a full-strength sink.
4. **Differential-erosion engineering.** From W1-L (sink edits erode 0.96% vs highway
   4.5%) + W1-M (highway reset, leak 27-34%). Program: measure erosion rate vs
   subspace write-traffic across many subspaces, durations, recipes -> if one
   decay-vs-traffic curve fits, placement-by-intended-lifetime ("half-life
   engineering") becomes a design rule. MUST resolve the mark-vs-function amplitude
   confound first (stamps at edit-scale amplitudes — one cheap arm).
5. **Sink-aware gradient compression.** The sink carries ~20% of gradient energy and
   produces ~no motion; naive top-k gradient compression transmits those components
   FIRST. Arm: data-parallel fine-tune with sink-excluded top-k vs naive top-k at
   matched bandwidth; convergence + retention readouts. REFUTER: no convergence gain
   at matched bandwidth (leak/variance effects eat the saving).
6. **Extraction via change of basis + rate-of-change checkpoint format.** gamma-fold +
   global rotation -> sink as a contiguous coordinate block (current measured ceiling:
   one global rank-32 basis captures 0.523 of each layer's q_proj sink; union-k
   captures more at 5-7% overhead). Format: stable block (shipped once per family,
   leak-law-priced) + per-fine-tune highway motion coefficients (r=8 already carries
   75.3% task recovery). Deliverable: format spec + one end-to-end demo.
7. **Quantization advantages — continue (user: "we have shown early promising
   results").** Standing results to build on: core-column protection beats
   outlier-column at 3-5 bits (EFFECT passed; COMPOSITION with highway-delta failed);
   KV/activation routing 1.0-2.2x; leak law 432/432. Next arms: (a) replicate the
   protection-list win on Llama/Qwen using their census banks; (b) chase the
   composition failure mechanistically (WHY do protection and highway-delta interfere
   at +2.5 ppl?); (c) KV-cache variant at longer context where activation outliers
   actually bite.

8. **Single-model sink predictor (from user's cross-lineage address question,
   2026-08-14).** Coordinate indices carry no meaning across families, so only
   PROPERTIES generalize — but the mechanism implies the address is computable from
   the BASE MODEL ALONE: accumulate per-coordinate gradient magnitude + sign-
   consistency over a data batch; predict suppressed coordinates; compare against the
   measured consensus banks (5 families available as ground truth). If it works: sink
   maps for models with NO fine-tune zoo, on release day. REFUTER: predictor recovers
   the address no better than activation-magnitude baselines. Cheap (forwards +
   backwards on a batch per model). Also record the open scaling puzzle: address-set
   size 39/2048 (gemma), 46/2048 (qwen), 108/3072 (llama), ~400/4096 (mistral) — no
   clean law; mistral is an outlier to explain.

9. **Universality table completion (user's "city grammar" question, 2026-08-14;
   user-confirmed as todo).** Three sink properties are confirmed cross-family
   (existence, coordinate spikiness, sparsity band). The EIGHT candidate universals,
   each a row of the table with its check:
   - verticality (cross-layer shared-coordinate fraction; FROM EXISTING BANKS, CPU)
   - q_proj scoping (per-type census cells; FROM EXISTING BANKS, CPU)
   - not-outlier-dims (Llama's published outlier indices vs our spike list; CPU)
   - load-bearing (FUNC-style input ablation, one foreign base; GPU, small)
   - activation share (B1-style e_U on one foreign base; GPU, small)
   - input-addressability (W1-I search on one foreign base; GPU, small)
   - late formation (Pythia suites replication of W0-9; CPU-heavy)
   - inheritance (needs a second lineage with parent-child pairs; roster search first)
   Deliverable: one table, property x family, every cell measured/pending/refuted.

10. **DIRECTION 1 — grid-aware by design ("registers-in-width", user-confirmed todo
    2026-08-14; user directive: capture ALL math so we know exactly what happens).**
    Reserve the first k coordinates of the residual stream at init as a sanctioned sink.
    EXACT modifications (each is a separate switch; the spec must ablate them
    independently, never as a bundle):
      (a) norm gains: gamma_i fixed = 1 for i<k (reserved block keeps no learnable
          per-coordinate gain);
      (b) optimizer: reserved block uses ONE subspace-level second moment
          v_blk = EMA(mean_{i<k} g_i^2) instead of per-coordinate v_i (this is W1-S's
          valve as a design primitive; gain g = 1 default);
      (c) init: writers' rows into the block scaled s in {0, 0.1, 1} (does the network
          need seed traffic to adopt the block?).
    MEASUREMENTS (all logged per checkpoint): principal angles between the emerging
    consensus bottom-subspace and the reserved block (adoption curve); leverage
    spectrum INSIDE and OUTSIDE the block; max |x_i| outside the block (does giving
    outliers a home reduce wild magnitudes elsewhere?); matched-budget loss curves.
    CONFOUNDS to control: parameter-count delta from (a) is k params/layer — negligible
    but state it; LR sensitivity of (b) — sweep; seed-matched control pretrains
    mandatory (>=2 seeds). REFUTER: adoption angle stays at the Haar band — the network
    ignores the sanctioned block and builds its sink elsewhere (itself a major result:
    address is chosen by function, not by availability).

11. **DIRECTION 2 — rotation-equivariant training (user-confirmed todo 2026-08-14;
    same math-rigor directive). Symmetry statement to engineer and then test:**
    Let G = O(d) act on the residual stream x -> Rx, with readers W -> W R^T, writers
    W -> R W, embeddings/unembeddings absorbing R (the gauge of file 06). Training is
    G-equivariant iff every operation AND the optimizer AND the init distribution
    commute with this action; then train(R.theta0) = R.train(theta0), so the
    DISTRIBUTION of learned structure is basis-invariant and coordinate-spiky sinks
    cannot form except through explicit symmetry breaking.
    THE COMPLETE GRID-AWARE INVENTORY (every one must be neutralized or declared —
    this list IS the experiment's core bookkeeping):
      (1) RMSNorm per-coordinate gains gamma  -> replace with ONE scalar gain per layer
          (rotation-invariant; note function class shrinks — declare, don't hide);
      (2) Adam/AdamW per-coordinate second moments -> use an equivariant optimizer:
          SGD+momentum (equivariant, trains poorly), Shampoo-class (Kronecker
          preconditioners are two-sided-orthogonally covariant), or Muon
          (msign(R G Q^T) = R msign(G) Q^T — Muon IS two-sided orthogonally
          equivariant, which is WHY the Muon natural experiment (item 3) tests this
          direction for free);
      (3) dropout (per-coordinate Bernoulli masks are grid-aware) -> off, or replaced
          by subspace/DropPath forms;
      (4) weight decay: ||W||_F-based is equivariant (fine); per-coordinate/decoupled
          variants on gains are not — audit;
      (5) fp quantization/mixed precision: per-coordinate rounding is weakly
          grid-aware — declare as residual symmetry breaking, bound its size;
      (6) RoPE: acts in head space AFTER projection — commutes with residual-stream
          G; verify once numerically, then cite.
    MEASUREMENTS: leverage spectrum of consensus structure (prediction: flat), max
    |x_i| distribution (prediction: no massive activations in coordinate sense),
    quantization difficulty (uniform-INT4 ppl gap vs grid-aware twin), and THE SAFETY
    RAIL TEST: fine-tune both twins identically and compare damage (hypothesis from
    W2-A/REFEREE: the equivariant twin, lacking Adam's sink-guardrail, takes MORE
    fine-tuning damage — the sink as accidental stabilizer, tested directly).
    COMPARISON RULE: match at equal VALIDATION LOSS, never equal steps (optimizer
    changes convergence speed; step-matched comparisons are confounded).
    REFUTER of the whole grid-aware theory: the equivariant twin still develops
    coordinate-spiky structure -> we missed a symmetry breaker; the inventory above
    is wrong or incomplete, and finding the leak becomes the result.

12. **Sink x induction heads (user's connection, 2026-08-14).** Hypothesis-to-kill:
    induction heads are principal READERS of the sink — the route on our road bed.
    Would jointly explain q-side concentration (prefix-matching is query-heavy),
    criticality, ICL affinity, and fine-tuning's forced avoidance. Three cheap arms:
    (a) identify gemma-2b induction heads (repeated-random-token test), measure their
    per-head q/k slices' input sensitivity restricted to sink vs twins (cached
    weights + one small job); (b) overlay induction-formation bump vs sink
    crystallization on the SAME OLMo suite (checkpoints in hand) — two-clock test;
    (c) resolve conserved-core's WAIVED pos-vs-induction discriminator (the
    under-determined label from 2026-06-19 is exactly this question). REFUTER:
    induction heads' read subspaces overlap the sink no more than twin band.
E1. **W1-E adapter stacking** — burned-vector x fine-tune coexistence (blocked on a
    working burner: runs after C5/W1-A-rerun produces one).
E2. **W1-W distillation-32** — student distilled on sink-activation matching vs
    hidden-state vs logits at equal budget. Unrun, small scale.
E3. **W1-F KV-cache quantization arm** — the named DARWIN arm (item 7c is its
    long-context extension; run the base arm first).
E4. **W1-V retry with a damaging reference** — VOID-NO-DAMAGE because the reference
    run improved instead of damaging (retention loss -0.97); rerun the conflict-
    scoring on a recipe/step-count that actually damages (W1-U's 400-step recipe
    qualifies: +1.62).
E5. **W1-T data ladder (parked, low priority)** — the refuter fired at one data
    point with a wide margin (3.1 ppl, 32x memory); the spec's {50,200,1000,full}
    ladder was never swept. Only fund if the leak-corrected restriction (project the
    UPDATE, not the gradient) is built first; otherwise the verdict stands.
E6. **WP-1 disposition** — folded into D7 (robotics charter): the dual-readout pilot
    only runs if a second-generation retention toolkit exists to test.

### DARWIN unrun-arm disposition table (every remaining arm, its home in this file)
| DARWIN arm | status | lives here as |
|---|---|---|
| W0-5 VLA census | unrun | standing item (pi0.5/native-pi0 discriminator rides along) |
| W0-9 replication | run (1 suite) | item 2 |
| W0-10 | VOID-underpowered | D4 (parked) |
| W0-11 | logs-unavailable | D3 (retry, OLMo logs) |
| W0-13 | impossible (frame mismatch) | D2 (retry, compatible dictionary) |
| W1-A/B | VOID-INSTRUMENT | standing item (rerun on real-ICL task) + C5 |
| W1-C intercom | VOID at depth | closed (per-layer variant only if a use appears) |
| W1-E stacking | unrun | E1 |
| W1-F KV quant | unrun | E3 + 7c |
| W1-G repair | unrun | standing item (top priority post-fold) |
| W1-Q gauge | unrun | standing item + feeds item 11 |
| W1-T ladder | partially run | E5 (parked) |
| W1-V conflict scores | VOID-NO-DAMAGE | E4 |
| W1-W distill-32 | unrun | E2 |
| W2-B regime probe | unrun | A5 |
| W2-C pretrains | unrun | items 10 + B2 |
| W2-D curriculum/transplant/attribution | unrun | B4 + B5 + B6 |
| W2-E tenants/inheritance | unrun | B3 |
| WP-1 pilot | unrun | E6 -> D7 |
| S2-A/B flagships | not-run-by-rule | D7 (new charter required) |
| S2-C sidecars | not-run-by-rule | C8 + C9 (salvaged, standalone) |

## Standing items already queued (unchanged)
- W1-G repair-pi0 readers (top-ranked direction; unrun)
- W1-Q gauge rotation fine-tune (cleanest TENANT causal test; dry-runs 8/8)
- W1-A/B rerun on a task with REAL ICL lift (VOID-INSTRUMENT at 2B; the ICL-sink causal
  question is open, not refuted)
- W2-A Muon per-bank motion rows: mine the existing atlas before any new spend
- W0-5 VLA ecosystem census (pi0 image-into-core discriminator rides here)

## Sweep additions (2026-08-14, full-conversation audit — "no stone unturned")

### A. Mechanism completions (open threads of the five-program arc)
A1. **Motion-matched REFEREE successor** — core-specificity of the low-dose gains at
    matched realized motion. REFEREE's own named successor; fell off the queue. 
A2. **The breathe ceiling** — W1-S opened the valve to 21x safely; REFEREE's full
    SGD-dose destroyed. The band between is unmapped. Extend the gain ladder until
    damage begins; check REFEREE's power law picks up. Also: retention readout on the
    breathe arms (g4 was slightly BETTER than stock on both metrics — unexplained).
A3. **Opus-review settling experiments** (banked pre-compaction, never specced):
    per-coordinate Var(g)/m^2 vs subspace-projected consistency diagnostic;
    scalar-denominator normalized-SGD arm; epsilon non-negligibility check at the
    0.2x regime.
A4. **Sink-vs-BOS-machinery timing** — project the sink banks onto EARLY OLMo
    checkpoints' activations (artifacts on hand): if the attention-sink machinery
    exists early but avoidance crystallizes at 80.9%, the address story needs the
    two-stage form (structure early, concrete late).
A5. **W2-B optimizer-regime probe** (unrun DARWIN arm): flow-matching imitation +
    small RL — do non-supervised gradients respect the sink? Also the census
    confound's second discriminator (everyone-uses-AdamW).
A6. **DOME-nuisance vs sink overlap** — is DOME's gradient-covariance outlier
    subspace our sink seen from the Hessian side? One projection, cached objects.
A7. **W1-S dose-anchor defect** — the REFEREE-dose lookup resolved to 0.0 (grabbed a
    boolean key). Fix the lookup, log the defect, re-derive the intended anchor.

### B. Structure census completions
B1. **Output-side census** — ALL existing measurements are input-space (ΔW^T ΔW).
    The row-space consensus (ΔW ΔW^T) has NEVER been computed. One CPU pass over
    cached deltas; possibly a second, different sink.
B2. **Evict-the-core (C5) + scrambled-position (C8) pretrains** — were folded into
    W2-C and died with it; they are separate switches from item 10 and must survive.
B3. **Two-tenants (C6) + distillation inheritance (C7)** — does an output-only
    student grow its sink at the SAME coordinates? (function-carries-address test).
B4. **Core transplant at init (1.4)** — still unrun.
B5. **Curriculum, REVERSED** — the skeleton-first premise is killed by late
    crystallization (80.9%); the surviving hypothesis is quality-data-LATE (near
    crystallization). New experiment, opposite sign, W0-9's timing as the dial.
B6. **Data attribution (7.5a)** — which data batches write the sink during
    pretraining (gradient-core alignment scoring on public suites).
B7. **Language-variance anomaly** (HUMBOLDT F9a) — sink energy shifts ~10% across
    languages vs 4.5% random; never explained; contradicts pure-addressing stories.

### C. Products / practical arms proposed in-conversation, never queued
C1. **Fine-tune linter** — the weight-diff report: highway profile, core leak,
    leak-law degradation forecast, damage forecast via motion^1.42, recipe class,
    nearest-known-checkpoint. All components measured; packaging arm.
C2. **Merge-compatibility pre-check** — W1-P killed our merger, not the diagnostic:
    predict TIES-merge damage from highway-collision profiles across pairs of the 24.
C3. **Progressive fine-tune delivery** — productize W1-D's r=8 result (75.3%
    recovery at half ship cost): capability-first streaming format demo.
C4. **Black-box resonance fingerprinting** — W1-I's resonant texts as an API-level
    lineage probe (no weights needed): stability within family vs across families,
    testable on the five census bases.
C5. **Prompt priming** — resonant preamble x ICL amplification composition (distinct
    from VOIDed W1-A/B; requires a task with real ICL lift first).
C6. **OOD detector sharpening** — rescore existing B1 corpora with resonance-informed
    features (free; AUC 0.69 baseline to beat).
C7. **Sampled telemetry** — W1-X's honest 33% overhead at 1-in-100 sampling ~0.3%;
    wrapper + drift-detection power test.
C8. **Observatory + basis cards release** (ex-stage-2 sidecar, died with G0 but is
    CPU-only and standalone): HF-wide gemma family tree + published census banks +
    derivation manifests. Needs its own small spec now that stage 2 is closed.
C9. **Repair-at-large** (ex-sidecar): if W1-G repair-pi0 works, 2-3 wild HF models
    with documented lost faculties.

### D. Instrument debts and process items
D1. **Regenerate W2-F summary** — stale `composition_passes: true` field contradicts
    the corrected verdict (post-critic-artifact-desync class).
D2. **W0-13 retry with a compatible dictionary** — Gemma Scope frames mismatch our
    2048-dim banks (they are gemma-2); find/train a gemma-1-compatible feature set
    or drop 4.6 with evidence.
D3. **W0-11 retry against OLMo's published training logs** (we already hold the
    checkpoints from W0-9).
D4. **W0-10 parked** — recipe forensics VOID-underpowered; revisit when a roster
    with >=2 held-out minority-recipe models exists.
D5. **Ruscio et al. claim-level read** (cite-verify gate) before any result doc
    cites AGA.
D6. **Closeout propagation** — "gradient sink" into RESEARCH_INDEX/CURIOSITY/result
    docs at the post-critic fold; Curiosity Atlas artifact refresh with the DARWIN
    saga; stage-1 result document.
D7. **Robotics charter note** — stage 2 is closed by G0; the user's robotics vision
    is NOT dead but requires a fresh spec on fresh grounds (post-critic, only if the
    retention toolkit earns a second generation).

## Gate before all of this
DARWIN stage-1 critic pass (different model, S3 access verified) -> fold -> registry/
CURIOSITY updates. No successor freeze before the fold. Priority within this file
after the fold: W1-G repair + A1/A2 (mechanism), 9 (universality), 8 (predictor),
C8 (standalone release), then the architecture axis (10/11).
