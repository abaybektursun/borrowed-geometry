# Pre-registration: compress the frozen 2.93B Gemma substrate (Walker2d-led, multi-task)

**Date**: 2026-04-26
**Status**: pre-reg, not yet executed
**Owner**: ab@abay.tech
**Worktree**: TBD (`../ntm-frozen-gemma-compress`)
**Targets paper §**: §1, §4.7, §4.8, §9 (Walker2d), §11 (related work), §12 limit 1, Appendix K

---

## 1. Motivation

Current paper claims "borrowed geometry": frozen Gemma 4 31B L24-29 (~2.93B params, 6 layers) acts as a reusable substrate. Walker2d Gemma-DT result: 76.2 ± 0.8 (n=3) vs Chen 2021 DT 74.0 on D4RL Walker2d-medium, at 0.43× trainable params.

**Reviewer objection**: 2.93B frozen is not "free". The result is consistent with "you smuggled a 31B model and called it borrowed."

**Goal**: prove the borrowed-geometry claim survives compression. Specifically:
- (a) Show frozen-subset can be cut to ≤500M without losing Walker2d parity.
- (b) Show the geometry can be distilled into a ≤100M *non-frozen* student (no Gemma at inference).
- (c) Show the distillation gain is not explained by student capacity alone (negative controls).
- (d) Quantify the load-bearing circuit as a number ("Walker2d needs ~X params of Gemma").

If any of (a)-(d) succeeds, paper claim hardens. If all fail, paper claim narrows to "with 2.93B frozen, you get parity at 0.43× trainable" — weaker but honest.

---

## 2. Pre-flight (must complete before any compression claim)

### P1 — Dataset alignment audit

Current Walker2d configs (`configs/GemmaDT_walker2d_medium_s{42,1337}.yaml`) use D4RL **walker2d-medium**. 2026 strong baselines (AGT 104.1, Q-Transformer, GDT) typically report on **medium-replay** or **medium-expert**. Without alignment, comparisons are invalid.

**Actions**:
1. Read configs, confirm split string + dataset hash.
2. Run Gemma-DT on walker2d-medium-replay AND walker2d-medium-expert, n=3 each.
3. Run Chen 2021 DT (or report from paper) on same splits for parity table.
4. Update §9 baseline table with all three splits.

**Compute**: ~2 days GH200 (3 splits × 3 seeds × ~3h).
**Deliverable**: `docs/WALKER2D_SPLIT_AUDIT.md` with split × method matrix.

### P2 — Add 2026 DT baselines to §9

If we claim our method is competitive, we must compare against current SOTA, not just Chen 2021.

| Method | Walker2d-medium normalized (target) | Source |
|---|---|---|
| Chen 2021 DT | ~74 | original paper |
| AGT (Adv-Guided DT) | unknown on medium (104 on m-replay) | TechRxiv 1276968 |
| Q-Transformer | unknown | arXiv 2405.17098 |
| GDT (Graph DT) | unknown | scis 169101 |
| LSDT | unknown | OpenReview NHMuM84tRT |

**Actions**:
1. Re-run AGT public code on walker2d-medium n=3 (or report if authors did).
2. Add Q-Transformer + GDT if code public; else cite + flag missing data point.
3. Score under our normalization protocol (paper §9.1).

**Compute**: ~1 week GH200.
**Deliverable**: `docs/DT_BASELINES_2026.md`.

**Risk**: AGT/Q-Transformer code may be brittle / unmaintained. Allocate 2 days for setup before declaring failure; if blocked, cite numbers from papers with explicit caveat.

---

## 3. Tier 1 — Layer-drop curve (cheapest, mandatory)

### E0 — Frozen-layer subset sweep

Reviewer's first question: "do you really need 6 layers?" If reassessing-layer-pruning result (arXiv 2411.15558) generalizes, dropping last few layers + light tune may suffice.

**Variants** (all on walker2d-medium, n=3 each):
| Code | Frozen layers | Frozen params | Trainable |
|---|---|---|---|
| E0_6L | L24-29 (current) | ~2.93B | ~26M |
| E0_5L_first | L24-28 | ~2.44B | ~26M |
| E0_5L_last | L25-29 | ~2.44B | ~26M |
| E0_3L_mid | L25-27 | ~1.46B | ~26M |
| E0_3L_named | L26-28 (named-head core) | ~1.46B | ~26M |
| E0_2L_named | L26-27 | ~977M | ~26M |
| E0_1L_27 | L27 only (TxtCopy head layer) | ~488M | ~26M |
| E0_1L_26 | L26 only (binary-copy #2 head) | ~488M | ~26M |

**Hypotheses**:
- H0a: 3L_named ≥ 75 (within 1σ of 6L). Justification: §3 mechanism analysis shows L26-28 is the named-head triple.
- H0b: 1L_27 ≥ 70. Tests whether single named-head layer alone suffices.
- H0c: monotone in layer count is FALSE — named-head subsets beat random subsets at matched count.

**Decision rule**:
- If H0a confirmed: paper-§4.7 control table updated, frozen budget cut 2× for free.
- If H0b confirmed: stronger mechanism claim — single layer of borrowed geometry suffices for offline RL.
- If both fail: revise §3 mechanism narrative; named-head story may be task-specific to copy/addition.

**Compute**: 8 variants × 3 seeds × ~3h = ~72 GH200-h ≈ 3 days.
**Deliverable**: `docs/WALKER2D_LAYERDROP.md` + `results/E0_*/metrics.json`.

---

## 4. Tier 2 — Compression headline

### E1 — MOHAWK distillation: Gemma slice → Mamba student

**Reference**: Bick & Wang 2024-25 "Transformers to SSMs" (arXiv 2408.10189), Phi-Mamba codebase.

**Three-stage protocol**:
1. **Mixer-level distill**: align Mamba mixer outputs to Gemma attention outputs per-layer.
2. **Hidden-state distill**: align residual-stream activations.
3. **End-to-end distill**: minimize task-loss on student outputs while regularizing hidden alignment.

**Student arch**:
- Mamba-1 / Mamba-2 architecture, ~50-100M params.
- Same input/output interface as the Gemma slice (token embeddings in, residual-stream-shaped features out).
- Initialized via "Mamba in the Llama" (arXiv 2408.15237) recipe — reuse Gemma attn weights for fast convergence.

**Distillation data**:
- D4RL Walker2d-medium trajectories (primary).
- AR + CA R90 + addition data mix (secondary, for multi-task generalization).
- ~3B token equivalent total.

**Variants**:
| Code | Student | Distill data | Test tasks |
|---|---|---|---|
| E1_Mamba50_Walker | 50M Mamba | Walker2d only | Walker2d |
| E1_Mamba100_Multi | 100M Mamba | Walker2d + AR + CA + add | Walker2d, AR, CA, addition |
| E1_Tx50_Walker | 50M Transformer | Walker2d only | Walker2d |
| E1_Tx100_Multi | 100M Transformer | Walker2d + AR + CA + add | Walker2d, AR, CA, addition |

Why two student archs: Mamba shows architecture-portability; Transformer student lets us preserve attention heads for §3 mechanism continuity.

**Pre-reg targets** (n=3 each):
- H1a: E1_Mamba100_Multi Walker2d ≥ 75 (within 1σ of 6L Gemma-DT 76.2).
- H1b: E1_Mamba100_Multi AR L30 ≤ 0.06 (matches DS-PROC PR #30 result 0.052).
- H1c: E1_Mamba100_Multi CA R90 L20 ≤ 0.005 (within 50× of A5's 0.0001).
- H1d: E1_Tx100_Multi preserves named-head circuit (verified via §3 head ablation on student).

**Decision rule**:
- All four confirmed → headline "borrowed geometry distillable to 100M, architecture-portable, mechanism-preserving".
- H1a alone confirmed → "compression works, but mechanism shifts" — narrower claim.
- H1a fails → distillation insufficient; investigate via E5 loss ablations.

**Compute**: 4 variants × ~5 days distill = ~20 days GH200. Largest single budget item.

**Deliverable**: `docs/MOHAWK_DISTILL_RESULTS.md`, `results/E1_*/`, public student checkpoints.

### E2 — Minitron / Sheared-LLaMA structured prune

**Reference**: NVIDIA Minitron (arXiv 2408.11796), Sheared-LLaMA (arXiv 2310.06694).

Different mechanism than E1: prune the slice in place (depth + width), keep transformer architecture, fine-tune adapter.

**Protocol**:
1. Score per-layer / per-head / per-MLP-channel importance using task gradients (Walker2d return loss).
2. Prune to target FLOP / param budget.
3. Light recovery fine-tune (frozen pruned slice + trainable adapter, same protocol as Gemma-DT).

**Variants**:
| Code | Target frozen params |
|---|---|
| E2_500M | 500M |
| E2_200M | 200M |
| E2_50M | 50M |

**Pre-reg targets** (n=3):
- H2a: E2_500M Walker2d ≥ 75.
- H2b: E2_200M Walker2d ≥ 72.
- H2c: E2_50M Walker2d ≥ 68 (still beats Chen 2021 74.0? unlikely; more likely matches).

**Compute**: ~2 weeks GH200.

**Deliverable**: `docs/MINITRON_PRUNE_RESULTS.md`.

### Why E1 AND E2

Different compression mechanisms:
- E1: cross-architecture distill (Transformer → SSM). Tests **portability**.
- E2: intra-architecture prune. Tests **redundancy**.

Both surviving = strong story. One surviving = good story. Neither = paper claim narrows.

---

## 5. Tier 3 — Mechanism (the scientific number)

### E3 — Weight-sparse circuit discovery on Gemma slice

**Reference**: OpenAI 2025 "Weight-sparse transformers have interpretable circuits" (cdn.openai.com/pdf/41df8f28...).

**Protocol**:
1. Apply weight-sparse fine-tune to slice (or post-hoc lottery-ticket extraction).
2. Sweep sparsity targets; for each, evaluate Walker2d return.
3. Find minimum sparsity such that Walker2d ≥ 75. Report effective param count.

**Pre-reg target**:
- H3: minimum sufficient circuit ≤ 50M effective params (within Gemma slice).

**Decision rule**:
- H3 confirmed → §4.8 reports "Walker2d's load-bearing circuit is X params of Gemma" — concrete mechanism number.
- H3 fails (≥ 500M needed) → mechanism is distributed; named-head framing must soften.

**Compute**: ~2 weeks GH200.

### E4 — Walker2d head identification + transplant

**Reference**: paper §3 (head ablation protocol on copy/addition/AR).

**Protocol**:
1. Apply §3 head-ablation sweep to Walker2d Gemma-DT. Identify top-k heads by return-drop on ablation.
2. Compare top-k heads to copy/addition/AR's top heads. Are they the same (universal exaptation circuit) or task-specific?
3. Transplant ONLY top-k heads into a small Transformer student (E1_Tx variant). Test Walker2d return.

**Pre-reg targets**:
- H4a: Walker2d top-3 heads include at least one of {L26.28, L27.28} (already named for copy/addition).
- H4b: 5-head transplant (top-5 only) achieves Walker2d ≥ 70.

**Decision rule**:
- H4a confirmed → "computational exaptation is universal across discrete-sequential and continuous-control" — paper's strongest mechanism claim.
- H4a fails → exaptation is task-specific; narrows §3 framing.

**Compute**: ~1-2 weeks GH200 (head ablation is cheap; transplant student needs distill).

---

## 6. Tier 4 — Loss-function ablations

### E5 — Distillation loss family

On top of E1 winner, sweep loss functions to identify which geometric invariant is load-bearing:

| Code | Loss | Reference |
|---|---|---|
| E5_DSPROC | DS-PROC (current) | PR #30 |
| E5_FlexKD | Flex-KD (Jacobian-tangent) | arXiv 2507.10155 |
| E5_CosPress | CosPress (pairwise-angle) | OpenReview ZEhgODZkWU |
| E5_MSDCRD | Multi-scale CRD | arXiv 2502.05835 |
| E5_NoHint | end-to-end task loss only | baseline |

**Pre-reg targets** (n=3 on Walker2d):
- H5a: at least one of {DSPROC, FlexKD, CosPress, MSDCRD} > NoHint by ≥ 3 normalized points.
- H5b: best of the four matches E1_Mamba100 Walker2d.

**What we learn**: which geometric property of the substrate carries the signal (representation magnitudes / tangent dirs / pairwise angles / multi-scale stats).

**Compute**: 5 variants × 3 seeds × ~3 days distill = ~5 days each, ~5 weeks total. Run sequential after E1.

---

## 7. Negative controls (NON-NEGOTIABLE)

These are the experiments that make or break the paper. Without them, reviewer correctly says "you didn't show it was the *pretrained* geometry, just that distillation works."

### NC1 — Random-init teacher

Apply MOHAWK pipeline (E1) but with **random-init Gemma slice** as teacher (FRT analogue from §4.1).

**Pre-reg outcome**:
- If NC1_student Walker2d ≥ 75: distillation alone suffices → **paper claim collapses**.
- If NC1_student Walker2d ≤ 60: pretrained geometry necessary → paper claim survives.

**Compute**: 1 variant × 3 seeds × ~5 days = 15 days GH200. Run **alongside** E1.

### NC2 — Shuffled-target distillation

Distill on Walker2d trajectories but with returns / actions shuffled across episodes.

**Pre-reg outcome**:
- If NC2_student matches E1: student learned task-irrelevant signal. Distillation result is artifact.
- If NC2_student fails: distillation is task-grounded.

**Compute**: 1 variant × 3 seeds × ~3 days.

### NC3 — From-scratch student

Train E1's student arch (50M / 100M Mamba and Transformer) **from scratch** on Walker2d-medium, no distillation, n=3.

**Pre-reg outcome**:
- If NC3 ≥ 75: student capacity alone explains it. Paper claim collapses.
- If NC3 ≤ 60: distillation contributes ≥ 15 normalized points. Paper claim survives.

**Compute**: 4 variants × 3 seeds × ~2 days = ~24 days GH200. Run **alongside** E1.

### NC4 — Random-frozen Gemma (FRT-DT)

Already exists for CA/copy/AR (§4.1). Run for Walker2d: 6 random-init Gemma layers as "frozen teacher" for adapter, no distillation.

**Pre-reg outcome**:
- If FRT-DT Walker2d ≥ 75: random features suffice for offline RL; not pretrained-specific.
- If FRT-DT Walker2d ≤ 50: confirms §4.1 finding extends to Walker2d.

**Compute**: 3 seeds × ~3h = 1 day GH200.

---

## 8. Headline result table (target)

After all experiments succeed:

| Method | Trainable | Frozen at inference | Walker2d-medium (n=3) | Source |
|---|---|---|---|---|
| Chen 2021 DT | ~60M | 0 | ~74 | original |
| AGT 2026 (medium) | TBD | 0 | TBD | E0/P2 |
| Q-Transformer (medium) | TBD | 0 | TBD | E0/P2 |
| Gemma-DT (current) | ~26M | 2.93B | 76.2 ± 0.8 | §9 |
| Gemma-DT 3L_named (E0) | ~26M | ~1.46B | ≥75 (target) | E0 |
| Gemma-DT 1L_27 (E0) | ~26M | ~488M | ≥70 (target) | E0 |
| Mamba-distilled (E1) | ~100M | 0 | ≥75 (target) | E1 |
| Tx-distilled (E1) | ~100M | 0 | ≥75 (target) | E1 |
| Pruned-Gemma-DT (E2) | ~26M | ~200M | ≥72 (target) | E2 |
| Circuit-only (E3) | ~26M | ≤50M effective | ≥75 (target) | E3 |
| Head-transplant (E4) | ~26M | top-5 heads | ≥70 (target) | E4 |
| **NC1: random-teacher distill** | ~100M | 0 | **must be ≤60** | NC1 |
| **NC3: from-scratch student** | ~100M | 0 | **must be ≤60** | NC3 |

Two negative-control rows are the paper's load-bearing experiments.

---

## 9. Compute budget

| Experiment | GH200-days | Calendar weeks |
|---|---|---|
| P1 (split audit) | 2 | 0.5 |
| P2 (2026 baselines) | 5 | 1 |
| E0 (layer-drop) | 3 | 0.5 |
| E1 (MOHAWK distill, 4 variants) | 20 | 3 |
| E2 (Minitron prune, 3 variants) | 10 | 1.5 |
| E3 (weight-sparse circuit) | 10 | 1.5 |
| E4 (head transplant) | 7 | 1 |
| E5 (loss ablations, 5 variants) | 25 | 3 |
| NC1 (random-teacher) | 15 | 2 (parallel with E1) |
| NC2 (shuffled targets) | 3 | 0.5 |
| NC3 (from-scratch students) | 24 | 3 (parallel with E1) |
| NC4 (FRT-DT) | 1 | 0.2 |
| **Total** | **~125 days** | **~10-12 weeks (with parallelism)** |

Single GH200 box: ~12 weeks.
Two boxes (split E1/E5 vs E2/E3/E4): ~6-8 weeks.

---

## 10. Execution order (priority-weighted)

### Phase 0 — Validity (week 1)
- P1: split audit (parallel with E0)
- E0: layer-drop curve
- NC4: FRT-DT Walker2d
- **Decision gate**: if E0 finds 1L_27 ≥ 70, the paper has a fallback claim even if E1 fails.

### Phase 1 — Headline (weeks 2-5)
- E1: MOHAWK distill (4 variants)
- NC1: random-teacher (parallel with E1)
- NC3: from-scratch students (parallel with E1)
- P2: 2026 DT baselines (parallel)
- **Decision gate**: if NC1 ≥ 75, paper claim dies; pivot to "distillation works for offline RL" framing without borrowed-geometry claim. If E1 ≥ 75 AND NC1 ≤ 60, paper hardens.

### Phase 2 — Mechanism (weeks 6-8)
- E3: weight-sparse circuit
- E4: head transplant
- E2: Minitron prune
- NC2: shuffled-target distill
- **Decision gate**: at least one mechanism experiment (E3 or E4) must give a concrete number for §3.

### Phase 3 — Refinement (weeks 9-12)
- E5: loss ablations
- Multi-task validation (E1_Multi tested on AR + CA + addition)
- Final paper rewrite

---

## 11. Minimum viable submission scope (if compute-limited)

If we have only 3 weeks to ICLR/NeurIPS deadline:
- **MUST**: P1 + E0 + E1_Mamba100_Walker + NC1 + NC3 (Mamba-50)
- **SHOULD**: P2 (cite-only if can't run), E0_3L_named
- **SKIP**: E2, E3, E4, E5

This gives: split-validity, frozen-budget curve, one headline distill result, two critical negative controls. Defendable submission.

---

## 12. Files / deliverables

```
research/2026-04-26_walker2d_compression_plan.md  (this doc)
docs/WALKER2D_SPLIT_AUDIT.md                       (P1)
docs/DT_BASELINES_2026.md                          (P2)
docs/WALKER2D_LAYERDROP.md                         (E0)
docs/MOHAWK_DISTILL_RESULTS.md                     (E1)
docs/MINITRON_PRUNE_RESULTS.md                     (E2)
docs/WEIGHT_SPARSE_CIRCUIT_RESULTS.md              (E3)
docs/WALKER2D_HEAD_TRANSPLANT_RESULTS.md           (E4)
docs/DISTILL_LOSS_ABLATIONS.md                     (E5)
docs/NEGATIVE_CONTROLS_RESULTS.md                  (NC1-NC4)
configs/E0_*.yaml, E1_*.yaml, ..., NC*.yaml
results/E0_*/, E1_*/, ..., NC*/
checkpoints/E1_Mamba100_Multi/, E1_Tx100_Multi/    (for release)
```

---

## 13. Pre-reg statement

This plan was registered before any of E0-E5 / NC1-NC4 results were obtained. Outcome reporting will follow `docs/BASELINES.md` (best-checkpoint protocol) at commit SHA fixed at start of each experiment. No re-running on the same seeds with different protocols. Decision rules in §3-§7 are binding.

Failure modes are paper outcomes too: if NC1 ≥ 75, that is the paper. If E0_3L_named ≥ 75 but E1 fails, paper claim is "minimal frozen subset suffices, but not distillable" — interesting in itself.

Author: ab@abay.tech, 2026-04-26.

---

## 14. References

- Bick & Wang 2024-25, MOHAWK Transformer→Mamba: [arXiv 2408.10189](https://arxiv.org/abs/2408.10189)
- Wang et al., Mamba-in-the-Llama: [arXiv 2408.15237](https://arxiv.org/pdf/2408.15237)
- NVIDIA Minitron: [arXiv 2408.11796](https://arxiv.org/html/2408.11796v1)
- Xia et al., Sheared-LLaMA: [arXiv 2310.06694](https://arxiv.org/abs/2310.06694)
- Reassessing Layer Pruning in LLMs: [arXiv 2411.15558](https://arxiv.org/html/2411.15558v1)
- OpenAI Weight-sparse circuits 2025: [paper PDF](https://cdn.openai.com/pdf/41df8f28-d4ef-43e9-aed2-823f9393e470/circuit-sparsity-paper.pdf)
- Flex-KD task-tangent: [arXiv 2507.10155](https://arxiv.org/html/2507.10155)
- CosPress angle preservation: [OpenReview ZEhgODZkWU](https://openreview.net/forum?id=ZEhgODZkWU)
- MSDCRD multi-scale CRD: [arXiv 2502.05835](https://arxiv.org/html/2502.05835)
- AGT Advantage-Guided DT: [TechRxiv 1276968](https://www.techrxiv.org/users/901853/articles/1276968)
- Q-Transformer: [arXiv 2405.17098](https://arxiv.org/pdf/2405.17098)
- Graph Decision Transformer: [scis 169101](http://scis.scichina.com/en/2025/169101-supplementary.pdf)
- LSDT: [OpenReview NHMuM84tRT](https://openreview.net/forum?id=NHMuM84tRT)
- Diffusion Policy Distillation D4RL: [ScienceDirect S089360802500574X](https://www.sciencedirect.com/science/article/abs/pii/S089360802500574X)
- RACTD reward-aware distillation: [arXiv 2506.07822](https://arxiv.org/html/2506.07822)
- Retrieval-Aware Distillation Transformer→SSM: [arXiv 2602.11374](https://arxiv.org/html/2602.11374)
