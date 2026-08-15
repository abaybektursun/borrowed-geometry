# MERCATOR journal — continued (2026-08-15)

Continues `2026-08-14_mercator_journal.md`. Append-only; nothing backfilled.

## M-B1, fourth launch (`results/mercator_b1e`)

`b1d` was **SIGKILLed at exit=137** by its own 5-hour budget, after completing the 24-checkpoint
stream — including **one transport retry that worked**, which is the guard added as M-D14 doing
its job — and all 18 down_proj cells. It died partway through gate_proj.

**Measured rate on the wide types: ~6 minutes per cell.** That is memory bandwidth, not arithmetic:
each Lanczos matvec streams the whole 2.1 GB Gram, so the cost is (number of matvecs) x (matrix
size). Two knobs follow, and neither is a silent tune — both are named constants gated by the
existing dense-equivalence test:

- **Krylov basis width** 2k+8 rather than 4k+1: a wide basis costs a full pass over the matrix per
  restart vector.
- **Convergence tolerance 1e-9** rather than machine precision: every statistic in this program
  consumes a SUBSPACE, and an eigenvector good to 1e-9 and one good to 1e-15 give the same one.

Relaunched with all seven types in one pass and a **480-minute** budget, sized from the measured
rate rather than from an estimate: ~2 h of stream plus ~2 h of wide-type eigen-work plus the cheap
types. Streaming once matters — three partitioned runs would re-stream ~300 GB each time.

### down_proj is complete and consistent across three independent runs

The avoidance ratio and leverage concentration reproduced across `b1`, `b1d` and their partial
predecessors: ratio falls from ~0.21 in the middle layers to **0.0475 at L17**, with core/haar
leverage_max rising to **28.95**. Recorded as a stable measurement; the complete run supersedes it
for the artifact of record.

### Defect ledger

- **M-D15.** M-B1's budget was set from an estimate rather than a measured rate, twice. The second
  time the measurement existed (~6 min/cell from `b1d`) and the fix was to size the budget from it.
  Blast radius: wall-clock only; per-cell banks are durable and the stream is the only repeated
  cost.
