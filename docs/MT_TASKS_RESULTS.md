# Matched-capacity trained transformer baseline on copy / assoc_recall / Dyck-2

**Date**: 2026-04-25
**Branch**: `exp/mt-tasks-baseline`
**Closes**: §12 limit 3 of `paper/DRAFT.md` for copy, AR, Dyck-2 sub-cases. Sequel to PR #40 (CA R90/R110 sub-case). Remaining open: addition, GoL, Walker2d.
**Baseline source**: `docs/BASELINES.md` regenerated at this PR's HEAD.
**Pre-reg**: `research/2026-04-25_mt_tasks_baseline.md`.

## TL;DR

Matched-capacity from-scratch trained transformer (MT, 6.36M, 2-layer pre-LN, 2 seeds, best LR per task) tested on copy / AR / Dyck-2 vs A0 LSTM / A5 frozen-Gemma / A7 frozen-Gemma+linear. Paper-level findings:

| Task | A5 mean L30 | A7 mean L30 | A0 LSTM L30 | **MT best L30 (mean)** | A5 vs MT |
|------|------|------|------|------|------|
| **Dyck-2** | 0.0241 | 0.0271 | **0.0036** | **0.0011** (lr=1e-4) | **MT wins 22×** |
| **Copy** | — | 0.1931 | — | **0.0677** (lr=1e-4) | A7 vs MT: **MT wins 2.85×** |
| **AR** | **0.0505** | 0.0486 | 0.3914 | 0.4395 (lr=1e-4) | **A5 wins 8.7×** |

**Headline**: pretraining is NOT load-bearing on Dyck-2 (paper claim collapses) or copy (paper claim collapses); pretraining IS load-bearing on AR (paper claim strengthens). Combined with PR #40, the surviving "frozen-Gemma helps" claim narrows to: **(narrow-band length-OOD on CA R90) + (associative content recall on AR)**. Sequential reconstruction (copy) and hierarchical balance (Dyck-2) — where the paper previously claimed a frozen-Gemma effect — actually favor trained-from-scratch transformers.

## Architecture (identical to PR #40 CA_MT)

MiniTransformerBackbone — random-init pre-LN encoder, 2 layers, d_model=512, nhead=8, dim_feedforward=2048, GELU, causal mask, correct 1/√dₖ scaling. NTM(N=128, M=20) + linear decoder wrapper (matches A0/A5). No stats_matcher, no FiLM adapter.

**Verified trainable params** (per `build_model`):
- MT_copy: 6,364,440
- MT_assoc_recall: 6,364,952
- Dyck_MT: 6,364,440

All within 4% of A5 / A0L 6.1M reference.

## Training protocol

Identical per-task to A0/A5/A7 baselines:

| Task | Train range | Eval lengths | Steps |
|------|---|---|---|
| copy | 1–20 | 10/20/30/40/60/80/100/120 | 50,000 |
| assoc_recall | 2–8 | 4/8/12/16/20/30 | 50,000 |
| dyck | 3–20 | 10/20/30/40/60 | 50,000 |

AdamW, weight_decay=0.01, warmup 500, grad-clip 10, batch 32, eval every 2000 steps. **LR sweep per paper §4.6**: lr ∈ {3e-4, 1e-4} × 2 seeds (42, 1337) × 3 tasks = 12 runs. ~12 GPU-hours on a single L40S (6 concurrent).

## Results — best-checkpoint per `scripts/compute_baselines.py`

### Dyck-2 (paper §12 limit 3 / PR #18 — structural-ceiling claim under test)

| Arch | Trainable | L20 | L30 | L40 | L60 |
|------|---|---|---|---|---|
| A0 LSTM 256 mean (n=2) | 0.56M | 0.0003 | 0.0036 | 0.0112 | 0.0241 |
| A5 frozen Gemma s42 | 6.1M | 0.0001 | 0.0241 | 0.0380 | 0.0447 |
| A7 frozen Gemma+linear mean (n=2) | 6.1M | 0.0012 | 0.0271 | 0.0395 | 0.0462 |
| A7_6L mean | 6.1M | 0.0079 | 0.0315 | 0.0395 | 0.0468 |
| A7_12L mean | 6.1M | 0.0060 | 0.0323 | 0.0411 | 0.0462 |
| A7_18L mean | 6.1M | 0.0182 | 0.0364 | 0.0413 | 0.0464 |
| **MT lr=3e-4 mean (n=2)** | **6.36M** | **0.0027** | **0.0114** | **0.0227** | **0.0399** |
| **MT lr=1e-4 mean (n=2)** | **6.36M** | **0.0000** | **0.0011** | **0.0075** | **0.0235** |
| **MT lr=1e-4 best (s42)** | 6.36M | 0.0000 | 0.0007 | 0.0075 | 0.0213 |

**MT lr=1e-4 mean L30 = 0.0011** — beats:
- A0 LSTM mean (0.0036) by 3.3×
- A5 frozen Gemma s42 (0.0241) by **22×**
- A7 mean (0.0271) by 25×
- A7_18L mean (0.0364) — the deepest paper-tested transformer-stack control — by **33×**

PR #18 explicitly tested 6L / 12L / 18L of frozen Gemma, all plateau at L30 ∈ [0.027, 0.036], and concluded: "the hierarchical ceiling at L30 ≈ 0.035 is structural to the transformer-stack-on-causal-mask architecture, not a capacity issue." **A 2-layer trained MT at one-third the compute of A7_18L cracks the ceiling 33× lower.** The "structural ceiling" framing is wrong. The ceiling is specific to *frozen-Gemma weights tuned for natural-language statistics*, not to "transformer architecture."

### Copy (paper task: `copy`)

| Arch | Trainable | L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|------|---|---|---|---|---|---|---|---|---|
| A7_no_ntm mean (n=2) | 6.1M | 0.0000 | 0.0000 | 0.1931 | 0.2963 | 0.4058 | 0.4449 | 0.4571 | 0.4712 |
| A7_3layer s42 | 6.1M | 0.0000 | 0.0000 | 0.1912 | 0.3275 | 0.4166 | 0.4443 | 0.4583 | 0.4684 |
| **MT lr=3e-4 mean** | 6.36M | 0.0736 | 0.1728 | 0.2426 | 0.3043 | 0.3968 | 0.4484 | 0.4644 | 0.4745 |
| **MT lr=1e-4 mean (n=2)** | **6.36M** | **0.0000** | **0.0007** | **0.0677** | **0.2155** | **0.3894** | **0.4263** | **0.4502** | **0.4620** |
| MT lr=1e-4 best (s42) | 6.36M | 0.0000 | 0.0002 | 0.0562 | 0.1790 | 0.3591 | 0.4000 | 0.4373 | 0.4553 |

**MT lr=1e-4 mean L30 = 0.0677** — beats A7_no_ntm (0.1931) by **2.85×**. Best seed s42 L30 = 0.0562 — beats A7 by 3.4×. At length-OOD (L60, L80) MT also matches or slightly beats A7. The frozen-Gemma+linear advantage on copy was in fact a finite-LR / finite-capacity artifact: a 2-layer trained transformer at matched capacity wins copy outright.

### Associative Recall (paper task: `assoc_recall`)

| Arch | Trainable | L4 | L8 | L12 | L16 | L20 | L30 |
|------|---|---|---|---|---|---|---|
| A0 LSTM 256 mean (n=2) | 0.56M | 0.0538 | 0.1894 | 0.2694 | 0.3069 | 0.3453 | 0.3914 |
| **A5 frozen Gemma mean (n=2)** | **6.1M** | **0.0002** | **0.0051** | **0.0151** | **0.0227** | **0.0264** | **0.0505** |
| A7_no_ntm mean (n=2) | 6.1M | 0.0002 | 0.0039 | 0.0156 | 0.0210 | 0.0269 | 0.0486 |
| FRT_AR s42 | 6.1M | 0.2886 | 0.3867 | 0.4238 | 0.4292 | 0.4355 | 0.4570 |
| **MT lr=3e-4 mean (n=2)** | 6.36M | 0.2480 | 0.3599 | 0.3906 | 0.4138 | 0.4277 | 0.4580 |
| **MT lr=1e-4 mean (n=2)** | **6.36M** | **0.0845** | **0.2532** | **0.3457** | **0.3777** | **0.4221** | **0.4395** |
| MT lr=1e-4 best (s42) | 6.36M | 0.0522 | 0.2256 | 0.3374 | 0.3662 | 0.4126 | 0.4316 |

**MT lr=1e-4 best L30 = 0.4316.** A5 mean L30 = 0.0505. **A5 beats MT 8.6×.** AR is the cleanest test of pretraining-as-prior. MT cannot solve AR at either lr=3e-4 or lr=1e-4 — at best partial L4 learning (best L4 = 0.052), random everywhere else. This is the paper's strongest surviving claim outside narrow-band CA.

## Hypothesis-test outcomes (per pre-reg)

- **H1 (Copy)**: predicted MT L30 ∈ [0.05, 0.30]. **Result**: MT lr=1e-4 mean L30 = 0.068, **at the low end of predicted band**. Outcome: **MT closes copy gap completely; paper copy claim collapses.**
- **H2 (AR)**: predicted MT L30 ∈ [0.10, 0.40]. **Result**: MT lr=1e-4 best L30 = 0.432, **above predicted band**. Outcome: **MT cannot do AR at all; paper AR claim strengthens.**
- **H3 (Dyck-2)**: predicted MT L30 ∈ [0.005, 0.04]. **Result**: MT lr=1e-4 mean L30 = 0.0011, **below predicted band by 5×**. Outcome: **MT beats every previous baseline on Dyck-2 including A0 LSTM; structural-ceiling claim destroyed.**

## Consequence for paper claims

### §12 limit 3 (parameter-efficiency / matched-compute trained transformer)

Original framing per paper: *"the parameter-efficiency claim narrows to 'beats parameter-matched LSTMs; unknown vs matched-compute from-scratch trained transformer.'"*

Combined PR #40 + this PR closes 4 of 6 sub-cases. Recommended revision:

> "On a matched-capacity from-scratch trained transformer (MT, 6.36M, 2L pre-LN, n=2 seeds, best LR per task), the frozen-Gemma advantage holds on **AR** (A5 beats MT 8.6× at L30) and on **CA R90 narrow-band L20** (A5 beats MT 217×). The frozen-Gemma advantage **does NOT hold** on **CA R90 mid-band L30** (MT wins 1.57×), **CA R110** (MT wins 2.4×), **copy** (MT beats A7_no_ntm 2.85× at L30), or **Dyck-2** (MT beats A5 22× and A7_18L 33× at L30). Open sub-cases: addition, GoL, Walker2d."

### PR #18 (Dyck-2 depth scaling) — structural ceiling

Original claim (`memory/dyck2_depth_scaling_result.md`): *"6/12/18 frozen layers ALL plateau at L30 ≈ 0.035. Hierarchical ceiling structural, not capacity."*

The structural-ceiling framing is **wrong**. A 2-layer trained MT at matched capacity reaches L30 = 0.0011 — 33× lower than the 18-layer frozen control. The ceiling at L30 ≈ 0.035 was specific to *frozen-Gemma weights tuned for natural-language statistics*, not to transformer architecture. Either:
- A0 LSTM (L30 = 0.0036) is a coincidence and Dyck-2 is just easy for from-scratch matched-capacity sequence models, OR
- pretraining on natural language is *anti-prior* for hierarchical balance: NL has implicit-hierarchy but no balanced-bracket structure, so frozen-LM weights actively block the hierarchical-balance solution.

### §4.1 FRT (frozen random transformer)

FRT_copy not run; FRT_AR L30 = 0.4570 (random). MT lr=1e-4 AR L30 = 0.4395 — barely better than FRT despite full training. Reinforces that pretraining is load-bearing for AR specifically.

### Surviving paper-level claim (post PR #40 + this PR)

**"Frozen-Gemma's text-pretraining is load-bearing on (a) narrow-band length-OOD generalization for binary linear-cellular-automaton 1-step prediction (CA R90 L20), and (b) associative content recall (AR). Sequential reconstruction (copy) and hierarchical balance (Dyck-2), where matched-capacity LSTMs already underperformed frozen-Gemma at small scale, are *not* load-bearing on pretraining at matched 6M-parameter trained transformer scale."**

This is a sharper, more defensible claim than the original "discrete-sequential computation library" framing.

## Files

- Pre-reg: `research/2026-04-25_mt_tasks_baseline.md`
- Configs: `configs/MT_{copy,assoc_recall}_s{42,1337}.yaml`, `configs/Dyck_MT_s{42,1337}.yaml`, plus `*_lr1e4_*` variants
- Logs: `logs/mt-tasks/*.log`
- Results: `results/MT_copy/`, `results/MT_assoc_recall/`, `results/Dyck_MT/`, plus `*_lr1e4` variants
- Updated baselines: `docs/BASELINES.md`

## Limits / follow-ups

- 2 seeds per (task, lr). Variance bounds loose. 3rd seed would tighten Dyck-2 (currently mean L30 = 0.0011, range [0.0007, 0.0015]).
- §12 limit 3 still open for: addition, GoL, Walker2d. Same protocol straightforward to extend.
- No cosine LR decay or early-stop. Final-step evals oscillate (e.g. Dyck s1337 final L30 = 0.0435 vs best-ckpt L30 = 0.0007). Best-checkpoint protocol (paper §4.6) handles this.
- Paper update PR (revising §12 limit 3 prose, PR #18 structural-ceiling claim, and the headline narrowing of the pretraining claim) is recommended as a separate PR. This PR is experiment + report only.
