# Large-GPU queue — vast.ai budget ($50, realized dollars)

Moved 2026-08-16 from `2026-08-14_queue_addendum_post_start.md` (pointer stubs remain there
under the original numbers). These are the items where H100/H200-class GPUs UNLOCK or
strongly accelerate the science. Compute: **vast.ai ONLY — the pg launcher and AWS are NOT
used for these items' GPU work.** No GPU-hour estimates appear anywhere (director directive:
the program's estimating record is bad — M-D15). The budget object is $50 of realized
vast.ai billing; the ordering below IS the budget policy — value first, bank per cell, stop
when the money stops. Executed under `2026-08-16_shackleton_program_spec.md`.

## V1 (was item 56, GPU rungs) — the scale ladder's activation-side cells

Activation-side measurements at model sizes our L40S fleet cannot hold, within ONE family
so scale is unconfounded (Qwen2.5: 7B → 14B → 32B → 72B-if-VRAM). Per rung, in bf16 (never
quantized — quantization perturbs the statistics under measurement): FUNC-style ablation
(sink vs matched-random vs TOP-ENERGY structured control — item 27's control is mandatory
here from the start), activation share, BOS/position-0 spike, M-8 predictor validation
(activation-magnitude address vs measured behavior). Deliverable: every headline activation
property as a function of scale; any sign flip is a paradigm-shift alarm. The CPU census
half of item 56 (pythia weight-space ladder) STAYS in the main queue.

**PRE-REGISTERED 2026-08-16, before the 72B rung runs (two-point regularity from 14B/32B):**
after gamma-correction, the strongest concentration cells sit in the LAST ~15% of depth at
both banked rungs (L40-47 of 48; L53-61 of 64). Prediction for 72B (80 layers): strongest
corrected cells in ~L68-79. If it holds, "boundary concentration at a fixed depth
FRACTION" is a three-point cross-scale regularity and joins the boundary program (main
queue items 22-25, 75-catch-2) as its activation-side, cross-family leg. If the 72B
maximum sits mid-stack, the regularity dies at the third point.
**CORRECTION-VALIDITY RIDER (director, same date):** dividing by gamma^2 can MANUFACTURE
spikes at tiny-gamma coordinates (the mirror of the confound). Every corrected cell
reports whether its max-coordinate falls in the bottom gamma decile; a corrected max that
lives on tiny gamma is flagged, and a gamma-floor robustness row (exclude bottom-decile
gamma coords) ships beside every corrected table.

## V2 (was items 55 + 29, merged; riders: multiverse tree, regeneration prelude) — the gauge ensemble

One training design, three sciences, all on PG1-3B with exact fp32 Adam (prohibition on
approximate Adam stands; big-VRAM cards hold exact states natively — this is why these
items moved):
(a) **M-Q task-loss replication** (item 29): rotated arms trained to better task loss in
    all 3 seeds (recompute the anchor from `results/mercator_mq2`, never quote). Replicate
    with fresh seeds + a second recipe. If it holds, this is the plasticity lever.
(b) **Attractor vs scar** (item 55): continue training rotated PG1 long; track per-coordinate
    activation spikiness, second-moment concentration, delivery into transported-old vs
    emerging-new bottom subspace. Three pre-named branches (fast re-form / paced by outlier
    re-growth / no re-form).
(c) **The multiverse tree** (fun #2, rider): N rotated gauges, identical recipe and seed;
    log the FIRST token of behavioral disagreement per pair + trajectory divergence.
    Same runs as (b) — the rider costs logging, not money.
Also rides: released-motion damage readout (item 29's core question) on the same runs —
ppl + task per gauge at matched steps.

## V3 (was item 57, dials a+b) — the frontier dials

Batch-size dial first (the mechanism predicts WEAKER parking at large batch — the forecast
that scopes every practical lever), then beta2 if funds remain. Substrate: gemma-2b
fine-tunes (2B fits exact-Adam on one big card with room for large true batches). Readout:
sigma^2/mu^2 per bank + delivery ratio vs batch size, full twin battery + top-energy
control. Dial (c) data-diversity and (d) optimizer-granularity STAY in the main queue
(they belong to the substrate program).

## V4 (was item 30 + fun #1 rider) — substrate scaling, EXPLICITLY LAST

Scale the from-scratch substrate (depth/width/steps/BOS structure) until the spike
criterion fires. Runs ONLY with remaining funds; every checkpoint banked incrementally so
whatever depth is reached is durable science. Rider when a sink forms: the regeneration
cut (evict mid-training, film the re-growth — same coordinates or elsewhere). The six
unlocked questions (eviction/transplant/inheritance/M-10/M-11-scalar/periodic-rotation)
execute in a LATER program — V4 only builds and banks the substrate.

## NOT moved (stay in the main queue)

Item 21/K3 (gated on its own mini-spec regardless of hardware; its activation-side node is
beyond this budget's design), items 22-28 (CPU/free — never spend GPU money on them),
items 32-38 except as noted, all censuses, the boundary program, fun #3 (newborn tissue —
pure CPU), fun #4/#5 (single-GPU class, not budget-critical).
