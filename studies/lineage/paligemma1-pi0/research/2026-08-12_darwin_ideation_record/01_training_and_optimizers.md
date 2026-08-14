# Lens 1 — optimizer engineer: faster/cheaper/better TRAINING

## 1.1 Frozen-GaLore (universal-basis low-rank optimizer states)
GaLore saves optimizer memory by projecting gradients onto a low-rank basis it recomputes
via SVD every ~200 steps. F5 says the basis is UNIVERSAL and KNOWN A PRIORI (anti32/highway,
rank≈8–32). So: ship the basis with the base model; optimizer stores m,v only in highway
coordinates. Per 2048x2048 matrix: moments go 2x4.2M -> 2x(32x2048)=131k floats (64x less),
and zero SVD recomputation cost. Risk: highway captures FT updates on AVERAGE; per-step
gradients may wander wider (DOME says gradient mass sits in few directions — compatible).
First test: fine-tune PG1 on one task with gradients projected onto anti32 vs full Adam
vs LoRA-rank-32. Cost: a few GPU-h. Metric: task score at matched steps + optimizer memory.

## 1.2 Let-it-breathe Adam (per-subspace second-moment override)
F10: small core motion HELPS. TENANT: Adam suppresses it. Invention: Adam variant with
denominator computed in a fixed subspace decomposition — inside core32 use a scalar
(subspace-level) second moment instead of per-coordinate, calibrated to deliver REFEREE's
λ=1/4 realized-motion dose. The dose that helped is now delivered BY the optimizer rather
than by post-hoc injection. First test: rerun one REFEREE task arm with the optimizer
variant vs stock Adam. Cost: ~2 GPU-h (2B model).

## 1.3 Skeleton-first curriculum
F11: core forms in pretraining; everything since avoids it. Hypothesis: the core is the
earliest-frozen structure = the "skeleton". Curriculum: spend the highest-quality data
early (skeleton formation), switch to bulk/noisy data after core crystallizes (detectable
via A1 pipeline on checkpoints). If the skeleton is what matters, data quality later is
cheap. First test: Pythia/OLMo public checkpoints — WHEN does the consensus core stabilize?
(pure analysis, no training). Then: two small pretrains with quality-early vs quality-late.

## 1.4 Core transplant at init (inherited infrastructure)
F11+F12: the object is 5MB and inherited. Graft base-model core coordinates (the ~100
columns/rows touching them, or the rank-32 branch (WU)Uᵀ per matrix) into a FRESH small
init; train; measure time-to-loss vs control init. If the conserved skeleton is generic
infrastructure, students get it for free. Cost: two small pretrains (~100M params, cheap).

## 1.5 Optimizer-fingerprint erasure (train past the artifact)
TENANT says avoidance is an Adam artifact; maybe capability is trapped behind it. Schedule:
Adam for 90% of FT then brief SGD tail ("annealing the suppression") — releases core motion
in its useful low-dose regime at the end. First test: one PG1 task FT with SGD tail vs
without, matched steps. Cost: ~2 GPU-h. (REFEREE successor already wants motion-matched
controls — this piggybacks.)
