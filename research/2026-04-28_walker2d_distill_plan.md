# Pre-registration: Walker2d Phase 2 — distillation + negative controls

**Date**: 2026-04-28
**Branch**: `exp/walker2d-distill` (off `exp/walker2d-compress` HEAD `d5d01db`)
**Worktree**: `../borrowed-geometry-distill`
**Owner**: ab@abay.tech (Agent 4)
**Compute**: L40S `ubuntu@54.210.7.55` + Modal H100 (`max_containers=5`)
**Parent plan**: `research/2026-04-26_substrate_extraction_plan.md` (Tier C + NC1, NC2, NC4)
**Phase 1 (precursor)**: PR #44 — 5L (L25-29) beats 6L baseline +1.66 norm at 1.2× compression

---

## 1. Goal

Phase 1 showed the frozen substrate compresses cheaply (5L > 6L baseline). Phase 2
tests whether the **borrowed geometry** can be **extracted into a small standalone
student**, with **0 Gemma forward at inference**, plus the load-bearing negative
controls.

Three paths to investigate, plus three controls. All experiments target
walker2d-medium-v2, best-checkpoint protocol, n=3 seeds where compute permits
(autonomous mode: start with n=1 s42, escalate to n=3 if signal positive).

Headline target: ≤100M params student, ≥75 normalized score (within 1σ of 6L
baseline 76.18), 0 frozen Gemma at inference.

---

## 2. Experiment matrix

### Headline path (Path A): 5L → student distill

| code | teacher | student | distill loss | hypothesis (n=1 s42) |
|---|---|---|---|---|
| **D1_5L_Tx100_s42** | E0_5L (L25-29 frozen) | 100M Tx, 8L × H=512 | hidden_MSE + action_MSE | ≥ 75 (matches 5L mean 77.84) |
| D1_5L_Tx50_s42 | E0_5L | 50M Tx, 6L × H=384 | hidden_MSE + action_MSE | ≥ 72 |
| D1_5L_Tx25_s42 | E0_5L | 25M Tx, 4L × H=256 | hidden_MSE + action_MSE | ≥ 68 (sanity floor) |

### Aggressive path (Path B): 1L_24 → student distill

L24 single-layer is the strongest 1L (mean 73.81). Best seed 79.05. If a 50M
student matches, the headline becomes **6× substrate compression + 0 Gemma at
inference**.

| code | teacher | student | hypothesis |
|---|---|---|---|
| D1_1L24_Tx50_s42 | E0_1L_24 frozen (L24 only) | 50M Tx | ≥ 72 |
| D1_1L24_Tx25_s42 | E0_1L_24 | 25M Tx | ≥ 68 |

### Mechanism path (Path C, deferred)

Head ablation on L24 vs L26-28 to identify which heads in L24 carry the
walker2d-relevant signal. **Defer** to a separate Phase 2b PR — needs head-
ablation tooling integrated with D4RL eval pipeline (heavier engineering).

### Negative controls (paper-load-bearing)

| code | description | must show |
|---|---|---|
| **NC1_RandTeacher_Tx100_s42** | Path A1 distill but teacher = random-init Gemma 5L | ≤ 65 (else borrowed-geometry claim collapses) |
| **NC2_Tx100_s42** | 100M Tx student trained from scratch, no teacher | ≤ 70 (else student-capacity alone explains) |
| NC2_Tx50_s42 | 50M Tx from scratch | ≤ 65 |
| **NC4_5L_FRT_s42** | E0_5L variant with random-init Gemma weights (no distill) | ≤ 60 (tests pretrained-specific) |

NC1 and NC4 are the load-bearing controls. If either passes baseline, the
borrowed-geometry claim narrows or collapses.

---

## 3. Implementation

### 3.1 NC4 — random-init Gemma 5L (Stage 1)

Add `random_init: bool = False` flag to `GemmaSlice` in `src/backbone.py`. When
`True`, skip `_load_weights()` — use the random `Gemma4TextDecoderLayer` init.

Config: copy `configs/E0_5L_walker2d_medium_s42.yaml`, set
`backbone.random_init: true`. No other code change. NC4_5L_FRT mirrors §4.1
FRT-DT but on walker2d.

### 3.2 Student Tx arch (Stage 2)

`src/walker2d/student_dt.py`:

```python
class StudentDecisionTransformer(nn.Module):
    """DT-shaped student. Same input encoder + decoder as GemmaDT, but the
    backbone is a small from-scratch causal Transformer instead of frozen Gemma.

    Inputs: states [B, K, state_dim], actions [B, K, action_dim],
            returns_to_go [B, K, 1], timesteps [B, K]
    Output: predicted_actions [B, K, action_dim]

    Args:
      state_dim, action_dim, context_length: standard DT.
      hidden_dim: student width (default 512).
      n_layers, n_heads: depth/width.
    """
```

Token interleave: (s, a, R) per step, K steps → 3K tokens. Causal mask. Standard
DT setup. Re-uses GemmaDT's `s_embed`, `a_embed`, `r_embed`, position embed.

Sizes:
- 100M: hidden=512, 8 layers, 8 heads, mlp=2048 → ~50M parameters (close enough
  for "100M" naming)
- 50M: hidden=384, 6 layers, 6 heads, mlp=1536 → ~20M
- 25M: hidden=256, 4 layers, 4 heads, mlp=1024 → ~5M

(Recompute exact param counts at instantiation; rename if off by >2×.)

Dispatch: `bb_type == "student_dt"` in `src/train_d4rl.py`. Reuses everything else
(D4RL data, eval, checkpointing, metrics.json).

### 3.3 Distill DT (Stage 3)

`src/walker2d/distill_dt.py`:

```python
class DistillDecisionTransformer(nn.Module):
    """Wraps a StudentDT + frozen GemmaDT teacher with hint loss.

    Forward returns:
      - student_pred_actions [B, K, action_dim]
      - aux_loss = MSE(project(student_h_last), teacher_h_last)
    """
```

Loss:
```
L = action_MSE(student_pred, target_action) + alpha * aux_loss
```

`alpha` is a config field (default 1.0).

Teacher: load `runs/E0_5L_walker2d_s2024/checkpoints/final.pt` (best n=3 by
norm 78.28), put model in eval() + no_grad. Hidden state extracted at the last
Gemma layer (L29) before the action head.

Student hidden state extracted at last Tx layer pre-norm.

Projection from student hidden_dim to teacher hidden_dim via `nn.Linear`,
trainable.

Dispatch: `bb_type == "distill_dt"` in `src/train_d4rl.py`.

### 3.4 Configs

| config | role |
|---|---|
| `configs/NC4_5L_FRT_walker2d_medium_s42.yaml` | random-init Gemma 5L |
| `configs/NC2_StudentTx100_walker2d_medium_s42.yaml` | from-scratch 100M student |
| `configs/NC2_StudentTx50_walker2d_medium_s42.yaml` | from-scratch 50M |
| `configs/D1_5L_StudentTx100_walker2d_medium_s42.yaml` | 5L→100M student distill |
| `configs/D1_5L_StudentTx50_walker2d_medium_s42.yaml` | 5L→50M |
| `configs/D1_5L_StudentTx25_walker2d_medium_s42.yaml` | 5L→25M sanity floor |
| `configs/D1_1L24_StudentTx50_walker2d_medium_s42.yaml` | 1L_24→50M Path B |
| `configs/D1_1L24_StudentTx25_walker2d_medium_s42.yaml` | 1L_24→25M |
| `configs/NC1_RandTeacher_StudentTx100_walker2d_medium_s42.yaml` | random-teacher |

All inherit GemmaDTFast hparams (lr=1e-4, batch=64, 100K iter, ctx=20,
target_return=5000, eval_every=10K, compile_backbone=true) unless noted.

For configs without a Gemma teacher (NC2 student-only): `backbone.type:
student_dt`, `backbone.hidden_dim: 512`, etc.

For distill configs: `backbone.type: distill_dt`, plus
`teacher: {start, end, model_dir, ckpt_path, random_init}` and
`student: {hidden_dim, n_layers, n_heads}`, plus `loss: {alpha: 1.0}`.

### 3.5 Run plan

Phase 2a (autonomous, n=1 s42 each on Modal H100, 5 concurrent cap):
1. **NC4 5L FRT** — cheapest, single-step
2. **NC2 Tx100, Tx50** from-scratch — moderate
3. **Path A D1_5L_Tx100, Tx50, Tx25** — main headline runs
4. **NC1 RandTeacher Tx100** — paired with Path A
5. **Path B D1_1L24_Tx50, Tx25** — stretch

Total: 9 runs. Modal cap 5 → first wave 5, second wave 4. ~1-3h each (varies
by depth + teacher load).

If signal good (Path A passes baseline), escalate to n=3 in Phase 2b.

---

## 4. Decision rules

- **Path A passes** (D1_5L_Tx100 ≥ 75) AND **NC1 fails** (≤ 65) AND
  **NC2 fails** (≤ 70):
  → Headline. Geometry is extractable, pretrained-specific, not student-capacity.
  → Replace 6L row in §9 with student row (100M, 0 frozen Gemma).
  → Promote to n=3 confirmation.

- **Path A passes** but **NC1 also passes**:
  → Distillation is general (any teacher works) — borrowed-geometry claim
    weakens. Reframe as "small student matches via distillation regardless of
    teacher". Different paper direction.

- **Path A fails** (< 75):
  → Distillation is insufficient. Try Path C (L24 mechanism + head transplant)
    or escalate to MOHAWK 3-stage.

- **NC4 passes** (5L random-frozen ≥ 60):
  → Random-frozen Gemma is enough — pretrained text-pretraining isn't doing
    much. §12 limit 1 reviewer concern partially valid: any 5-layer
    Transformer-shaped frozen substrate works.

- **Path B passes** (D1_1L24_Tx50 ≥ 70):
  → Even stronger headline: 6× substrate reduction + ≤50M student artifact +
    0 Gemma at inference.

---

## 5. Risk + mitigation

| risk | mitigation |
|---|---|
| Student arch unable to fit DT objective from scratch (low capacity) | Try larger sizes; the substrate-extraction plan §C suggested 50-150M |
| Teacher checkpoint load fails (E0_5L final.pt not present locally) | Re-train fresh teacher within distill script if needed; verify ckpt files synced before run |
| Hidden-state alignment doesn't help (action_MSE alone suffices) | Toggle `loss.alpha = 0` ablation as a fast check |
| Student hidden_dim != teacher hidden_dim mismatch | Use trainable projection (existing `mse_projection` from src/distill_losses.py) |
| Late-stage instability (universal in Phase 1) | Best-checkpoint protocol (CLAUDE.md mandate) |

---

## 6. Out-of-scope for this PR (Phase 3+)

- Mamba student (M8 MambaInLlama from substrate plan §2)
- EAP-IG circuit identification (§B1)
- Cross-Layer Transcoders (Anthropic CLT, §M3)
- AR / CA / Dyck / addition cross-task transfer
- n=3 confirmation of Path A winners

These belong to a follow-up PR after Phase 2 results land.

---

## 7. Pre-reg statement

This plan was registered before any D1_*, NC1_*, NC2_*, NC4_* runs. Decision
rules in §4 are binding. Best-checkpoint protocol per CLAUDE.md. Failure
outcomes are paper outcomes too: NC1 passing positive flips the headline.

n=1 s42 limitation acknowledged: any positive H verdict requires Phase 2b n=3
confirmation. Negative controls failing with n=1 are weaker than n=3 but
directionally informative.

Author: ab@abay.tech, 2026-04-28.
