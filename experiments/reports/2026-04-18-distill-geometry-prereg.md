# Pre-registration: Is Gemma's substrate portable via distillation?

**Created**: 2026-04-18T1938Z
**Agent**: agent-4
**Branch**: `exp/extract-distill-geometry`

## Hypothesis

Prior work established that a frozen mid-depth slice of Gemma 4 31B (L24–29)
acts as a reusable "computational substrate" for small NTM/linear decoders:
concrete measurable exploitation on copy, associative recall, addition, and
1D cellular automata (Rule 90). Across these tasks we have seen sample
efficiency, OOD length generalisation, and identifiable circuit reuse
(TxtCopy head at L27.28). This experiment asks: **is the substrate's
geometric information portable into a small trainable network via an
auxiliary alignment loss, so that the resulting "distilled student" can
reproduce Gemma's task-helping property at inference without touching
Gemma?**

If yes, we unlock a fifth exploitation mode (distillability ≈ deployment).
If no (partially or fully), that constrains what the substrate claim
actually means: it either lives intrinsically in the high-dimensional
weights, or it is compressible only on some dimensions (e.g. in-distribution
but not OOD).

## Student architecture

4-layer decoder-only transformer, causal mask, pre-LN, GeLU MLP.
- `hidden_dim=256`, `n_heads=4`, `head_dim=64`, MLP inner `2048`
- Learned positional embedding (we tried rotary in prior work, for symmetry
  with Gemma here use rotary if feasible; otherwise learned)
- Target trainable params: 4.7–5.3 M (comparable order to A5 6.1 M, well
  above A0 558 K, matched by construction against teacher-free baseline
  so any DS-* vs BS gap is not a capacity gap)

Teacher: frozen `GemmaSlice(24, 29)` — never updated.

Hint layer pairing (phase 1 = single hint; phase 2 optional multi-hint):
- Phase 1: student L4 (final) ↔ Gemma L29 (final)
- Phase 2: student L1↔L24, L2↔L26, L3↔L28, L4↔L29 (only if phase 1 clean)

## Auxiliary loss variants

All three are tested in parallel — we want a method comparison, not a single
point.

1. **MSE + projection** (DS-MSE)
   - Trainable `P_l: R^256 → R^5376` per hint layer.
   - `loss_aux = ||P_l(s_l) − g_l||² / d` with both tensors LayerNorm'd to
     control for scale blow-up.

2. **Linear CKA** (DS-CKA) — coordinate- and scale-invariant
   - `loss_aux = 1 − CKA(s_l, g_l)` where CKA uses the unbiased HSIC
     estimator (Song 2012) so we avoid small-batch bias.
   - To handle dim mismatch (256 vs 5376) we project the Gemma activation
     down to 256 with a **fixed random Gaussian projection** (seeded, shared
     across the run). Johnson–Lindenstrauss: pairwise Euclidean distances
     preserved ±ε with high probability, so CKA on projected Gemma ≈ CKA on
     Gemma (up to JL distortion).

3. **Procrustes residual** (DS-PROC)
   - Same fixed random projection of Gemma 5376→256.
   - Solve orthogonal `R ∈ O(256)` minimising `||s·R − g_proj||_F` via a
     differentiable orthogonal Procrustes (SVD pass on the covariance).
   - `loss_aux = residual_F / (B·T·d)`.

Scale-control for all variants: LayerNorm applied to both student and
Gemma activations before the aux loss (student ~ N(0,1) after LN; Gemma
heavy-tailed otherwise — see `gemma_stats_L29.pt`).

## Loss schedule (50 000 steps total)

| steps          | phase      | λ_task | λ_aux |
|----------------|------------|--------|-------|
| 0 – 5 000      | warmup     | 0      | 1.0   |
| 5 000 – 35 000 | joint      | 1.0    | 1.0   |
| 35 000 – 50 000| fine-tune  | 1.0    | 0.1   |

Rationale: geometry alignment before task learning; task takes over at the
end; aux kept warm but down-weighted in the final phase so the model does
not over-constrain to the teacher representation at the expense of task
accuracy.

## Conditions

| Tag   | Train uses Gemma? | Infer uses Gemma? | Trainable params    | Aux loss           |
|-------|-------------------|-------------------|---------------------|--------------------|
| BS    | No                | No                | ~5 M                | —                  |
| DS-MSE| Yes (cached acts) | No                | ~5 M + 1.4 M P_l    | MSE + trainable P  |
| DS-CKA| Yes (cached acts) | No                | ~5 M                | 1 − CKA (HSIC)     |
| DS-PROC| Yes (cached acts)| No                | ~5 M                | Procrustes residual|
| A7    | n/a               | Yes               | 113 K               | (existing result)  |
| A0    | No                | No                | 558 K               | (existing result)  |

Critical comparison: do DS-* approach A7 task performance at inference
without needing Gemma at inference?

## Tasks and eval lengths

4 tasks × 4 conditions (BS, DS-MSE, DS-CKA, DS-PROC) × seed 42 = 16 runs.
If clean signal, optional repeat at seed 1337.

| Task        | Train | Eval lengths              |
|-------------|-------|---------------------------|
| copy        | [3,20]| [10, 20, 30, 60, 120]     |
| assoc_recall| [3,20]| [4, 8, 12, 20, 30]        |
| addition    | [3,20]| [4, 8, 12, 16, 30]        |
| ca_rule90   | [3,20]| [10, 20, 30, 40, 60]      |

OOD discrimination: lengths beyond 20 probe OOD generalisation.

## Eval protocol

- Save checkpoints every 2 000 steps (full state for trainable params only).
- Pick **best checkpoint per task per length**, not final-step (per PR #20
  lesson). For each eval length, the reported number is the checkpoint that
  minimises bit-err **at that length**, with the step noted.
- Re-use the existing `evaluate()` harness in `src/train.py`.
- Dropout is 0.0 in the student (no LayerNorm swap needed at eval).
- Eval batch size 64, ≥ 256 samples per length.

## Numerical predictions (my honest bet, per task, per condition)

Reference anchors from existing repo results:
- A7 copy L30 ≈ 0.02, A0 copy L30 ≈ 0.20
- A7 assoc_recall L30 ≈ 0.05, A0 assoc_recall L30 ≈ 0.25 (exact: use legacy)
- A7 addition L16 ≈ small, A0 addition L16 ≈ mid
- A7 CA Rule 90 L30 < 0.001, A0 CA Rule 90 L30 ≈ 0.25

| Task    | Length | BS (pred) | DS-MSE | DS-CKA | DS-PROC | A7 (ref) |
|---------|--------|-----------|--------|--------|---------|----------|
| copy    | L20    | 0.05–0.10 | 0.03–0.08 | 0.03–0.08 | 0.03–0.08 | 0.005 |
| copy    | L30    | 0.15–0.25 | 0.10–0.20 | 0.10–0.20 | 0.10–0.20 | 0.02  |
| copy    | L60    | 0.35–0.48 | 0.28–0.42 | 0.28–0.42 | 0.28–0.42 | 0.10  |
| AR      | L12    | 0.08–0.15 | 0.06–0.12 | 0.06–0.12 | 0.06–0.12 | 0.02  |
| AR      | L20    | 0.15–0.25 | 0.10–0.20 | 0.10–0.20 | 0.10–0.20 | 0.05  |
| add     | L16    | 0.20–0.35 | 0.15–0.30 | 0.15–0.30 | 0.15–0.30 | 0.07  |
| CA R90  | L20    | 0.10–0.20 | 0.05–0.15 | 0.05–0.15 | 0.05–0.15 | 0.0005|
| CA R90  | L30    | 0.20–0.35 | 0.10–0.25 | 0.10–0.25 | 0.10–0.25 | 0.0010|

## My bet

**Scenario D (partial transfer) most likely**, with a secondary bet on
**Scenario B (in-dist only)** for CA Rule 90.

Reasoning: the substrate claim is about extremely high-dimensional mid-
depth geometry — 5376-d hidden — and the literature on representation
distillation (DistilBERT, TinyBERT, MobileLLaMA) consistently shows that
behaviour transfers but with diminishing returns on OOD length
generalisation. For CA Rule 90 specifically, the >1000× L20 A7 advantage
is probably driven by a very specific attention-geometry primitive (TxtCopy
head analogue) that a random-init small transformer cannot fabricate from
scratch — even with a dense aux loss, we expect a gap. For assoc_recall
and addition we expect ~half the A7-vs-baseline gap to close. On copy we
expect the biggest relative improvement because the task is most similar
to the identified TxtCopy primitive and 4 layers of student have enough
capacity to learn it with a teacher signal.

If the data goes to Scenario A (full transfer), that is the deployment
story (mode 5). If it goes to Scenario C (no transfer), that hardens the
substrate claim: the geometry is irreducible to small weights.

## Compute plan

- Agent 4 server: `ubuntu@192.222.57.51` (GH200 480 GB, fresh box — needs
  full setup: python env + HF download of Gemma 4 31B ~59 GB).
- Cache Gemma L29 activations on 50 000 task instances per task (bf16,
  zstd compression). Expected size: 50 000 × T_max × 5376 × 2 bytes ≈ 22 GB
  per task (T_max=42 for copy). Total ~90 GB across 4 tasks — fits on the
  3.9 TB disk comfortably.
- 10 % held-out validation slice from cache (5 000 instances), for
  DS-aux val-loss monitoring only. Task eval uses fresh random instances
  per PR #20 discipline.
- Runtime budget: 16 runs × ~6 h ≈ 96 h sequential; parallelise 2–3 at
  a time on GH200 ≈ 40–50 h wall.

## Git / artefact plan

- Commit pre-reg → implementation → cache script → smoke results → full
  results → report in logical chunks.
- Final PR: "Geometry distillation: is Gemma's substrate portable?"
- Results report: `experiments/reports/2026-04-18-distill-geometry.md`

## Anti-cherry-pick commitments

1. Best-checkpoint table vs A7 **best-checkpoint** (not A7 final).
2. Report all four scenarios honestly, even if partial/negative.
3. Hold-out 10 % of cache for val; report task perf on fresh samples only.
4. Unit-test distill losses: identity→0, orthogonal transform→non-trivial,
   gradient flow present.
5. Log all three aux-loss curves even for DS-* runs that do not use that
   loss (diagnostic cross-check).
