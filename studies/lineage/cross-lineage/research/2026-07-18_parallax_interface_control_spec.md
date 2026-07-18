# PARALLAX equal-token interface control

Status: **design frozen; paid action OFF**  
Scope: PG2 first, PG1 only after a separate post-PG2 decision  
Purpose: adjudicate the label-length confound before seed 29 or G3

## The question

The registered bean range screen used semantic answer strings containing 6, 4, and 2 processor-
labeled suffix tokens. Training pooled active tokens across the batch; evaluation normalized summed
candidate likelihoods. The registered result is mechanically valid under that interface, but it
cannot establish clean shared task range.

The control asks whether held-out range survives when four interface degrees of freedom are fixed:

1. **answer length:** candidates are A, B, and C and must receive equal actual processor suffix
   counts before model-weight hydration;
2. **letter prior:** three cyclic codebooks make every semantic class appear once as each letter;
3. **training weight:** suffix loss is averaged within each example before examples are averaged;
4. **evaluation:** summed likelihood is the single frozen control score, with mean likelihood kept
   only as a diagnostic; candidate ranking must agree between the two because lengths are equal.

No claim is made that their probabilities are equal: division by a common token count changes the
softmax temperature whenever that count is greater than one.

## Exact design

Every codebook starts from the exact fused checkpoint and uses the registered seed-17 item IDs,
order, batch schedule (`1ddf37c…`), rank-4/alpha-8 adapter, 16 updates, and lineage-specific LR
selected independently (`1e-5` in each lineage). The only scientific changes are the explicit
codebook prompt/output and per-example loss reduction. Confirmation items remain physically absent.

The three mappings are a complete Latin square:

| semantic target | cycle 0 | cycle 1 | cycle 2 |
|---|---:|---:|---:|
| angular leaf spot | A | B | C |
| bean rust | B | C | A |
| healthy | C | A | B |

PG2 goes first because it is the decisive boundary. PG1 is not automatically launched. If PG2
fails, shared bean range under this admissible recipe is dead and PG1 compute cannot rescue the
paired claim. If PG2 passes, PG1 receives its own no-create rehearsal and separate one-shot freeze.

## Frozen provisional branch

This remains a one-seed mechanical screen, never promotion. PG2 is provisionally green only if:

- all values are finite and at least two codebooks have positive held-out gain;
- the mapping-marginalized probability gain exceeds `0.01`;
- mapping-marginalized gain is strictly positive for every semantic class;
- passing codebooks move their objective by more than `0.01`;
- base performance is neither below `0.02` nor above `0.98`;
- actual A/B/C suffix counts are equal and stable, and sum/mean candidate rankings match exactly.

The observation that kills the shared-range route is PG2 failing any load-bearing interface gate
after a mechanically valid run. A green PG2 result licenses only a PG1 control attempt—not seed 29,
G3, promotion, or a single PG1→PG2 causal narrative.

## Spend and lifecycle

The H100 is not allowed to hydrate weight shards until the processor-only tokenizer gate passes.
On failure it publishes the small terminal report and destroys before model load. On success, the
existing guardian/S3 lifecycle applies: exact worker-ID acknowledgement, immutable versioned S3
archive and terminal, controller checksum/HEAD verification, immediate destruction, and repeated
zero-account proof. AWS S3 is the sole durable store; Vast storage is disposable instance scratch.
