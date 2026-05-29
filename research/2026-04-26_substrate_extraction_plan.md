# Pre-registration: extract borrowed-geometry from frozen Gemma slice into a small inference-time artifact

**Date**: 2026-04-26
**Status**: pre-reg, not executed
**Owner**: ab@abay.tech
**Compute**: L40S only
**Targets paper §**: §3 (mechanism), §4.7 (adapter capacity), §9 (Walker2d), §11 (related work), §12 limit 1, Appendix K
**Supersedes**: archived/2026-04-26_walker2d_compression_plan.md, archived/2026-04-26_walker2d_sota_borrowed_geom.md

---

## 1. Problem

Current setup: frozen Gemma 4 31B layers 24-29 (~2.93B params) + trainable adapter (~26M) → Walker2d DT 76.2 ± 0.8 vs Chen 2021 DT 74.0. Same substrate also drives copy, AR, CA R90, addition.

The 2.93B carrying cost at inference is the central reviewer objection. If the borrowed-geometry claim is real, the geometry must be **extractable into a small standalone artifact** that retains the advantage. Otherwise the claim collapses to "very large pretrained model + small head", which is uninteresting.

Goal: a single inference-time artifact ≤ 100M total params (target ≤ 50M) that matches Gemma-DT 76 ± 1 on Walker2d-medium and the §6 task suite, with **no Gemma forward at inference**.

---

## 2. 2025-2026 SOTA landscape (relevant subset)

| # | Method | Year | What it does | Fit for our setting |
|---|---|---|---|---|
| M1 | **Circuit Distillation** (Wang et al., arXiv 2509.25002) | Sep 2025 | CKA loss between teacher-student head pairs after ablation-impact mapping | **Direct** — distill L26.28/L27.28 into student heads |
| M2 | **EAP-IG / EAP-GP** (NeurIPS 2025, arXiv 2502.06852) | 2025 | Faster, more faithful edge attribution than ACDC | Identify minimum head set in L24-29 driving Walker2d |
| M3 | **Cross-Layer Transcoders** (Anthropic, transformer-circuits Mar 2025) | 2025 | Sparse dictionary replaces MLPs across layers | Replace Gemma MLPs (~80% of slice params) with sparse codes |
| M4 | **JumpReLU SAE** (Rajamanoharan, arXiv 2407.14435) | 2024-25 | SOTA SAE on Gemma 2 activations | Building block for M3 |
| M5 | **Function Vectors** (Todd/Bau ICLR 2024 + 2025 follow-ups) | 2024-25 | Single activation pattern encodes a task; emerges from a few heads | Single-task probe — cheapest possible transplant |
| M6 | **Wanda++** (arXiv 2503.04992) | Mar 2025 | Regional gradient pruning, +32% over Wanda, no full backward | Sparsify frozen Gemma by task-loss importance |
| M7 | **MaskLLM / ProxSparse** (arXiv 2409.17481, 2502.00258) | 2024-25 | Learnable masks with weights frozen; task-conditional | Per-task sparse masks on Gemma |
| M8 | **MambaInLlama v4** (arXiv 2408.15237) | Jun 2025 | Hybrid: keep 1/4 attention, distill rest into Mamba; reuse QKV proj | Keep load-bearing attention layers, drop rest |
| M9 | **Hybrid Linear Attention** (arXiv 2601.22156) | Jan 2026 | Lower distill-token cost; better long-context | Cheaper M8 variant |
| M10 | **SPREAD** (arXiv 2603.08763) | Mar 2026 | Subspace representation distillation for RL/imitation; aligns low-rank manifold | Manifold-preserving for DT specifically |
| M11 | **Proximity** (arXiv 2503.05530) + **KaVa** | 2025 | Pre-compute KV cache, kNN retrieval at inference | Walker2d-only deployment (closed traj distribution) |
| M12 | **GeomKD** (Springer 2026) | 2026 | Ricci curvature + Fisher info manifold loss | Geometry-only distill, beyond CKA |
| M13 | **AutoCircuit** (arXiv 2407.08734) | 2024 | Faithfulness metrics for circuit identification | Validation tool for M2 |

Skipped (less applicable):
- ROME/MEMIT descendants — wrong primitive for reusable computation
- Weight-sparse-from-scratch (OpenAI 2025) — requires re-pretraining
- DSLA-Serve — only useful if distilling full stack

---

## 3. Recommended pipeline (paper-aligned)

The paper's mechanism claim (§3) is **specific named heads do specific work**. Most rigorous extraction therefore identifies, then transplants, the actual circuit. Pipeline:

```
[Gemma L24-29 frozen]
        |
   M2 EAP-IG  ──→  identified head set S = {(L,H)} for each task t
        |
   M1 Circuit Distill  ──→  small student heads matched 1:1 with S via CKA
        +
   M3 Cross-Layer Transcoder  ──→  replace Gemma MLPs with sparse dict
        +
   M8 MambaInLlama recipe  ──→  remaining attention compressed (optional)
        |
      Student artifact (target ≤ 100M, ideally ≤ 50M)
```

This combination tests three claims simultaneously:
- (a) **Circuit identification**: there exists a small head set S sufficient for each task — testable via M2.
- (b) **Circuit transplant**: that head set can be reproduced in a small student — testable via M1 + downstream eval.
- (c) **Geometry portability**: the residual-stream geometry between heads is reproducible by sparse codes — testable via M3 reconstruction quality + downstream eval.

Each (a)/(b)/(c) succeeding independently is publishable. All three succeeding is the headline.

---

## 4. Experiments — ordered by paper-mechanism alignment × cost

### Tier A — Cheap floor / ceiling (no new methods, L40S, hours per run)

**A1 — Layer-drop curve**
- Keep current Gemma-DT recipe; vary frozen subset.
- Variants (n=3 each): L24-29 (current), L26-28, L26-27, L27 only, L26 only, L24 only.
- Tests: how much can we shrink the frozen slice without method changes?
- Frozen-param savings: 6→3→2→1 layers = 2-6× reduction.
- Pre-reg: H-A1 — `L26-28 ≥ 75` (within 1σ of 76.2). H-A1b — `L27_only ≥ 70`.
- Outcome use: floor for what M1-M3 must beat.

**A2 — From-scratch student (NC baseline)**
- Train each of {50M Transformer, 100M Transformer, 50M Mamba} from scratch on D4RL Walker2d-medium, no teacher. n=3 each.
- Pre-reg: H-A2 — none of these reach 75. If any does, paper claim about substrate necessity dies; pivot to "we found a good DT arch."
- Outcome use: ceiling for what distillation must beat to claim substrate matters.

### Tier B — Circuit identification (L40S, days)

**B1 — EAP-IG on Gemma-DT-Walker2d (M2)**
- Apply EAP-IG to identify minimum head set S_walker that drives return.
- Validate via AutoCircuit faithfulness metrics (M13).
- Compare S_walker to copy/AR/CA/addition circuits identified in §3.
- Pre-reg: H-B1 — `|S_walker| ≤ 12 heads`. H-B1b — `S_walker ∩ {L26.28, L27.28} ≠ ∅`.
- Outcome use: head-set targets for M1 distillation. If H-B1b confirmed, named-head exaptation is universal; if not, task-specific.

**B2 — EAP-IG on copy / AR / CA / addition Gemma runs**
- Re-run B1 protocol on §3 task suite to canonicalize circuits using a unified tool.
- Replaces / strengthens §3 head ablation tables with EAP-IG attributions.
- Pre-reg: H-B2 — published circuits in §3 confirmed by EAP-IG within ±1 head per task.

### Tier C — Headline distillation (L40S, days-week)

**C1 — Circuit Distillation (M1) with EAP-IG-identified head set**
- Student: 6-12 layer DT, ~50-150M total. Same input encoder + decoder as Gemma-DT.
- Loss: CKA between (Gemma S_walker head outputs) and (mapped student head outputs) on Walker2d trajectories + standard DT regression loss.
- Variants: C1_50M (6L Tx, ~50M), C1_100M (10L Tx, ~100M).
- Pre-reg: H-C1 — `C1_100M Walker2d ≥ 75`. H-C1b — `C1_50M Walker2d ≥ 72`.

**C2 — Cross-Layer Transcoder MLP replacement (M3)**
- Train CLT (JumpReLU activation, M4) over Gemma L24-29 MLPs on multi-task data mix (Walker2d + AR + CA + addition).
- Replace Gemma MLPs with CLT at inference; keep frozen attention.
- Resulting artifact: ~Gemma attention (still 6 layers worth) + CLT (~50-200M) instead of MLP stack.
- Pre-reg: H-C2 — `≥50% MLP replacement quality (Anthropic 2025 baseline)` AND `Walker2d ≥ 73`.

**C3 — MambaInLlama hybrid student (M8)**
- Keep 1-2 attention layers (those in S_walker), distill rest into Mamba. Reuse QKV from Gemma per M8 recipe.
- Multi-task distill data mix.
- Variant: C3_hybrid (1 attn + Mamba rest, ~100M).
- Pre-reg: H-C3 — `Walker2d ≥ 73`.

**C4 — Combined pipeline (recommended headline)**
- B1 finds S_walker → C1 distills heads → C2 replaces MLPs around them → C3 Mamba-compresses non-circuit attention.
- Run only if C1/C2/C3 individually succeed. End artifact target: ≤ 50M.
- Pre-reg: H-C4 — `≤ 50M params, Walker2d ≥ 75, AR L30 ≤ 0.06, CA L20 ≤ 0.005`.

### Tier D — Mechanism alternatives (L40S, days)

**D1 — Function vector extraction (M5)**
- Extract per-task function vector at the EAP-IG-identified attention heads.
- Inject into a small from-scratch DT residual stream at the student's analogue layer.
- Tests: can a single activation pattern replace the substrate's per-step computation?
- Pre-reg: H-D1 — `D1 Walker2d > A2 from-scratch baseline + 5 normalized points`. (Weak threshold; FVs likely insufficient for full DT control but useful as a probe.)

**D2 — SPREAD subspace distillation (M10)**
- RL/imitation-specific manifold alignment. Lower-rank target than CKA.
- Variant: D2_50M Tx student.
- Pre-reg: H-D2 — `D2_50M Walker2d ≥ 73`.

**D3 — Wanda++ task-importance pruning (M6)**
- Prune frozen Gemma slice using Walker2d return-loss gradients to identify load-bearing weights.
- Variants: D3_500M (target 500M frozen), D3_200M (target 200M frozen), D3_50M (aggressive).
- Pre-reg: H-D3 — `D3_500M Walker2d ≥ 75, D3_200M ≥ 73`.

### Tier E — Deployment-only amortization (L40S, days; not a paper claim)

**E1 — Neural cache (M11)**
- Pre-compute Gemma L24-29 activations over D4RL Walker2d-medium replay buffer.
- Replace Gemma forward with kNN + small MLP at inference.
- Tests: does Walker2d's closed trajectory distribution permit retrieval-only inference?
- Pre-reg: H-E1 — `E1 Walker2d ≥ 75 with cache ≤ 1GB`.
- Note: this does not generalize to in-context tasks (AR/copy with novel sequences); reported as deployment artifact only.

---

## 5. Negative controls (paper-load-bearing)

### NC1 — Random-init Gemma teacher
Apply C1, C2, C3 pipelines using random-init Gemma slice (FRT recipe from §4.1) as teacher.
- Pre-reg: H-NC1 — random-teacher students score ≤ 65 on Walker2d. If they match pretrained-teacher students, pretrained geometry is not the active ingredient; paper claim collapses. Required.

### NC2 — From-scratch students
Already in A2; results feed all distillation comparisons.

### NC3 — Random head transplant
Run C1 with EAP-IG-identified heads replaced by random heads from L24-29.
- Pre-reg: H-NC3 — random-head transplant scores ≤ 70. Tests whether identified circuit specifically (not just "any heads") matters.

### NC4 — Shuffled-target distill
Distill C1/C2 with action labels shuffled across episodes.
- Pre-reg: H-NC4 — shuffled-target student fails. Sanity check that distillation is task-grounded.

---

## 6. Headline target table

| Method | Trainable | Frozen at inference | Walker2d (n=3) | Notes |
|---|---|---|---|---|
| Chen 2021 DT | ~60M | 0 | ~74 | baseline |
| From-scratch 100M Tx (A2) | ~100M | 0 | < 75 (target) | NC ceiling |
| Gemma-DT (current) | ~26M | 2.93B | 76.2 ± 0.8 | reference |
| L26-28 only (A1) | ~26M | ~1.46B | ≥ 75 | 2× compression |
| L27 only (A1) | ~26M | ~488M | ≥ 70 | 6× compression |
| Wanda++ 500M (D3) | ~26M | ~500M | ≥ 75 | 6× compression |
| Wanda++ 200M (D3) | ~26M | ~200M | ≥ 73 | 15× compression |
| Circuit-distill 100M (C1) | ~100M | **0** | ≥ 75 | **0 frozen at inference** |
| CLT MLP-replace (C2) | ~50M attn + ~200M CLT | ~250M total | ≥ 73 | drops MLP cost |
| MambaInLlama hybrid (C3) | ~100M | 0 (or 1-attn-layer) | ≥ 73 | cross-arch |
| Combined pipeline (C4) | ~50M | 0 | ≥ 75 | **headline: 60× compression, no frozen LM** |
| Function vector (D1) | ~50M | 0 (vector only) | A2 + 5 | single-task probe |
| SPREAD (D2) | ~50M | 0 | ≥ 73 | manifold variant |
| Neural cache (E1) | ~10M | 0 (~1GB cache) | ≥ 75 | deployment, not paper claim |
| FRT-distill (NC1) | ~100M | 0 | **must be ≤ 65** | paper-killer if positive |
| Random-head transplant (NC3) | ~100M | 0 | **must be ≤ 70** | mechanism control |

If C4 ≥ 75 AND NC1 ≤ 65 AND NC3 ≤ 70: paper headline locks. Geometry is extractable, mechanism is the identified circuit, not generic capacity.

---

## 7. Decision tree

```
A1 layer-drop done
  │
  ├─ L26-28 ≥ 75? ─── yes ──→ free 2× compression. Update §4.7 with new floor.
  │                  └── no ──→ named-head subset insufficient; mechanism is distributed.
  │
B1 EAP-IG done
  │
  ├─ |S_walker| ≤ 12? ── yes ──→ proceed to C1 with S_walker as target.
  │                     └── no ──→ circuit is too distributed for transplant; pivot to D2 (SPREAD).
  │
C1, C2, C3 run in parallel
  │
  ├─ any ≥ 73? ── yes ──→ run C4 combined pipeline.
  │              └── no ──→ pivot to E1 (deployment cache) as honest fallback.
  │
NC1 (random-init teacher) run alongside C1/C2
  │
  └─ NC1 ≤ 65? ── yes ──→ pretrained geometry necessary; claim survives.
                  └── no ──→ paper claim collapses; reframe.
```

---

## 8. What gets shipped to the paper

If C4 + NC1 + B1 succeed:
- **§3 update**: EAP-IG-canonicalized head sets per task; named heads replaced by attribution-grounded list.
- **§4.7 update**: new "Substrate is extractable" subsection; report C4 artifact size and Walker2d/AR/CA/addition results.
- **§9 update**: Walker2d table gets the C4 row as a Gemma-DT-equivalent at 0 frozen cost.
- **§11**: cite Wang 2025 Circuit Distillation, Anthropic CLT 2025, EAP-IG 2025, Todd/Bau FVs, MambaInLlama, SPREAD, Wanda++.
- **§12 limit 1**: closed — substrate carrying-cost addressed.

If only A1 + Wanda++ succeed:
- Paper claim weakens to "borrowed geometry is partially compressible (e.g. 6× via pruning) but not fully extractable into a standalone artifact." Honest narrowing.

If NC1 fires positive:
- Paper headline reframes to "small DT students benefit from any 6-layer Transformer-shaped frozen substrate, pretrained or random." Major rewrite needed; would still be a finding worth publishing but in a different direction.

---

## 9. Open design questions (need user input before implementation)

1. **Student arch flexibility for the headline (C4)**:
   - (a) Strict-Transformer student (preserves head-level mechanism claim) OR
   - (b) Mamba/hybrid student (cleaner compression, weaker mechanism claim).
   - Default: (a) for C1 + (b) for C3 — run both, compare.

2. **Multi-task vs per-task distill**:
   - (a) One student per task (Walker2d, AR, CA, addition independently) OR
   - (b) Single student handling all (multi-task distill).
   - Default: per-task for Tier B-C bring-up, multi-task for C4 final.

3. **EAP-IG dependency**:
   - Public EAP-IG implementations exist (Hanna et al. NeurIPS 2025); requires Gemma-shaped attribution tooling. If integration is heavy, fall back to the §3 head-ablation protocol we already run, with a note that EAP-IG validation is deferred.

4. **CLT scope (C2)**:
   - Train CLT on (a) Walker2d traj only, (b) Walker2d + AR + CA + addition mix, (c) Walker2d + general text (geometry-preserving, larger compute).
   - Default: (b) — multi-task without text overhead.

---

## 10. Pre-reg statement

This plan was registered before any of A1-E1 / NC1-NC4 results were obtained. Outcome reporting follows `docs/BASELINES.md` best-checkpoint protocol at commit SHA fixed at start of each run. Decision rules in §4-§7 are binding. Failure outcomes are paper outcomes too: if NC1 fires positive, the paper changes direction rather than being suppressed.

Author: ab@abay.tech, 2026-04-26.

---

## 11. References

- Wang et al., **Circuit Distillation**, [arXiv 2509.25002](https://arxiv.org/abs/2509.25002)
- Reih et al., **Distilled Circuits** (diagnostic), [arXiv 2505.10822](https://arxiv.org/abs/2505.10822)
- Hanna/Zhang et al., **EAP-GP / EAP-IG**, [arXiv 2502.06852](https://arxiv.org/abs/2502.06852)
- Hybrid attribution+pruning circuit discovery, [arXiv 2510.03282](https://www.arxiv.org/pdf/2510.03282)
- Anthropic, **Cross-Layer Transcoders / Attribution Graphs**, [transformer-circuits.pub/2025/attribution-graphs/methods.html](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- Anthropic, **Biology of an LLM**, [transformer-circuits.pub/2025/attribution-graphs/biology.html](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- Rajamanoharan et al., **JumpReLU SAEs**, [arXiv 2407.14435](https://arxiv.org/abs/2407.14435)
- Todd, Bau, **Function Vectors**, [functions.baulab.info](https://functions.baulab.info/)
- **Adaptive Task Vectors**, [arXiv 2506.03426](https://arxiv.org/abs/2506.03426)
- **Task Vector Bases**, [arXiv 2502.01015](https://arxiv.org/pdf/2502.01015)
- **DisTaC: Conditioning Task Vectors via Distillation**, [arXiv 2508.01148](https://arxiv.org/abs/2508.01148)
- **Wanda++**, [arXiv 2503.04992](https://arxiv.org/html/2503.04992v1)
- **MaskLLM**, [arXiv 2409.17481](https://arxiv.org/pdf/2409.17481)
- **ProxSparse**, [arXiv 2502.00258](https://arxiv.org/html/2502.00258)
- Wang/Bick et al., **MambaInLlama v4**, [arXiv 2408.15237](https://arxiv.org/abs/2408.15237)
- **Hybrid Linear Attention Done Right**, [arXiv 2601.22156](https://arxiv.org/html/2601.22156v1)
- **SPREAD: Subspace Representation Distillation**, [arXiv 2603.08763](https://arxiv.org/html/2603.08763)
- **Proximity (KV-cache approximate retrieval)**, [arXiv 2503.05530](https://arxiv.org/html/2503.05530v3)
- **GeomKD**, [Springer 2026](https://link.springer.com/chapter/10.1007/978-981-95-4094-5_4)
- **AutoCircuit / Faithfulness Metrics**, [arXiv 2407.08734](https://arxiv.org/pdf/2407.08734)
- **OpenAI Weight-Sparse Transformers**, [arXiv 2511.13653](https://arxiv.org/abs/2511.13653)
- **OpenAI circuit_sparsity repo**, [github.com/openai/circuit_sparsity](https://github.com/openai/circuit_sparsity)
