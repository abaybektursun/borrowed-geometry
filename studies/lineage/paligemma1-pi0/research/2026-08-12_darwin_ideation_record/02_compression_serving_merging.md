# Lens 2 — systems/serving engineer: SMALLER models, cheaper serving

## 2.1 Universal-basis delta compression (one basis, a thousand fine-tunes)
F5: every FT delta concentrates in the same rank-≈8–32 highway. Store a fine-tune as
coefficients in the shipped highway basis: per matrix ~32x2048 numbers instead of
2048x2048 (64x). A hub serving N fine-tunes of one base stores the base once + tiny
coefficient files (S-LoRA-style batched serving falls out for free, but works on FULL
fine-tunes post-hoc, not just LoRA-trained ones). Reconstruction error is measurable NOW
from A4 data: 1 - (energy captured). First test: compress ft-vqav2's delta to highway-only,
eval battery delta. Pure CPU + one eval.

## 2.2 Conservedness-aware quantization
F2+F3: ~100 coordinates are (a) load-bearing, (b) never changed by FT. Quantize them once,
carefully, with a per-base-model codebook reused across ALL fine-tunes of that base
(FT never rewrites them — the codebook cannot go stale). Everything else: aggressive
low-bit. This is the outlier-channel special-casing quantization already does, but with a
new guarantee: FT-invariance of the protected set. First test: verify the top-leverage
coordinate list is IDENTICAL across the 24 FTs' weights (pure CPU), then INT4-everything +
fp16-core eval vs uniform INT4.

## 2.3 Interference-free model merging (highway traffic control)
Model merging (task arithmetic, TIES) suffers interference. F5 explains WHY: all task
vectors crowd into the same rank-8 subspace — collisions are structural, not accidental.
Invention: merge in highway coordinates explicitly — decompose each task vector, detect
per-direction collisions (sign conflicts in an 8-dim space, enumerable), allocate
directions or orthogonalize residuals into the highway's unused complement. First test:
merge 2–4 of the 24 PG1 FTs naive vs highway-aware, run the battery. CPU + evals.

## 2.4 Prune-by-conservedness
B1: complement-of-(core ∪ highway) carries BELOW-chance activation energy (0.013).
Rank directions by consensus-write-energy x activation-energy; prune the doubly-cold ones
first. First test: structured rank reduction per matrix guided by the atlas vs magnitude
pruning at equal sparsity; eval delta. Cheap.

## 2.5 32-number distillation targets
F4: core carries 10x-chance energy — a natural 32-dim/layer summary of the stream.
Distill a student by matching ONLY the teacher's core32 activations (18x32 numbers/token)
instead of full logits/hidden states: tiny bandwidth, maybe most of the value. First test:
small-scale distill with core-match loss vs hidden-state-match at equal budget.
