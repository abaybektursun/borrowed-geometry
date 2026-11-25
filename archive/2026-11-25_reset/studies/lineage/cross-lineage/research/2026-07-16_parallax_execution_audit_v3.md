# PARALLAX execution audit v3 — reopen the independent training path

**Scope:** execution order only. No estimand, arm, threshold, candidate order, confirmation firewall,
lineage firewall, or claim boundary changes.

## Audit verdict

Version 2 contains one post-result dependency bug. `artifact_factorial_rehearsal` requires
`graft_confirmation`, but the frozen graft discovery landed `VOID_NO_NATIVE_RANGE`. The registered
branch rule correctly cancels graft confirmation, connector repair, and shared-vision extensions.
It must not also cancel task-range measurement: the core spec explicitly allows behavioral, tower,
task-range, and fine-tuning observatory work to continue when G2 fails, and the task-range estimand
does not require a valid graft assay.

Version 3 therefore decouples training-pipeline certification from the dead graft branch. It does
not resurrect or reinterpret the graft. It replaces the old fusion-factorial rehearsal prerequisite
with a free-LoRA task-range rehearsal because that is the actual pipeline whose scale decision comes
next.

## Highest-leverage next sequence

1. Run weight-free planted trainer tests locally. They must catch a masked-loss failure, a false
   held-out gain under shuffled labels, a non-identity zero LoRA, optimizer-scope leakage, changed
   frozen parameters, nondeterministic data order, and a bad resume.
2. Rent the literal cheapest Vast.ai H100 offer that passes the frozen suitability gate. Run a
   real-checkpoint zero-step/one-update smoke capped at 30 minutes. This is mechanical only; it reads
   training and discovery rows, never confirmation data, and emits no scientific verdict.
3. On that gated H100, run exactly one end-to-end free-LoRA cell, including interruption, resume,
   evaluation from the written
   checkpoint, adjudication, figure stub, upload, deletion, remote restore, and exact checksums.
4. Use the measured cell—not an inherited estimate—to decide whether the provisional census itself
   triggers the big-run law. If it does, stop and require a signed packet.
5. Run only the paired perception MDE: `vr_a_beans_balanced`, seed 17, in both lineages. If either
   lineage lacks provisional range, advance once to the next frozen perception candidate,
   `vr_b_fashion_category`. This is at most four science cells and five cells including the rehearsal.
6. Require a content-hashed `GO` packet before expanding to the remaining three classes. Require a
   second packet before any second-seed expansion. One seed can route the next experiment but cannot
   promote; promotion still needs two independent discovery seeds in each lineage.

This ordering puts the first useful training result in the first paid science cell and the first
causal-rail range comparison in the smallest lawful paired MDE. It also prevents the rehearsal plus
eight nominal census cells from crossing the cumulative cell threshold merely because they were
split across stage names.

## Causal rails and comparison scope

- **Primary rail:** `SigLIP + Gemma 1 -> PaliGemma 1 -> pi0`, with `pi0.5` optional.
- **Supporting rail:** `SigLIP + Gemma 2 -> PaliGemma 2-pt -> PaliGemma 2-mix`.
- Both fusion jumps are first-class experimental edges. The shared SigLIP coordinate system made a
  bounded bridge assay legal; it did not make Gemma 1 and Gemma 2 one weight-space lineage.
- Shared experiments use the same grammar, splits, controls, and normalized verdicts. Language-space
  weights, raw thresholds, and raw directions are never compared across Gemma generations.
- The pi and PaliGemma-2-mix endpoints use native readouts. Their results are analogous stage studies,
  not direct replications of one another.

## What the current results cancel—and what they do not

`VOID_NO_NATIVE_RANGE` cancels graft confirmation, connector repair, and extensions of the shared
vision bridge. `REDESIGN_KL_QUADRATIC_IDENTITY` cancels PG1 replay, top-8/operator maps, Q projection,
Q-constrained training, Q compression, and Q-curve claims. These are closed branches, not missing
experiments.

Neither landing cancels G3 task range, free-LoRA trajectories, empirical random sketches, the
within-lineage fusion factorial, interface/access studies, or later-specialization studies. Those
remain scientifically missing. The immediate priority is G3 because every broad fine-tuning,
shared-write, access, and practical adaptation claim depends on demonstrating that a task can move in
both bases.

## Compute and MLOps firewall

PARALLAX uses a new Vast.ai-only execution surface under `infra/vast/parallax`. Modal, AWS, and old
deployment/orchestration code are out of scope. Historical training code may inform a scientific
primitive only after that primitive is extracted, independently tested, and wired into the new
runtime; no legacy launcher, storage assumption, secret path, resume protocol, or cost estimate is
inherited.

The H100 market is queried at rental time across all regions. “Cheapest” means the lowest-priced H100
offer that passes the registered reliability, CUDA/runtime, disk, network, SSH, cache, and durable
return gates. A cheaper listing that cannot pass bootstrap is rejected before source/model transfer
and before science.

## Remaining pre-rental blockers

- The new trainer and evaluator do not yet exist under the PARALLAX Vast runtime.
- Planted loss, optimizer-scope, determinism, interruption/resume, and adjudicator tests are not yet
  banked.
- A real-model zero/one-update H100 packet is not yet banked.
- No one-cell training/recovery measurement exists, so H100 time, memory, bytes, and upload-rate
  projections remain unknown.
- Therefore no range launch packet can honestly be signed yet.

The correct immediate action is implementation and local gating, not H100 rental.
