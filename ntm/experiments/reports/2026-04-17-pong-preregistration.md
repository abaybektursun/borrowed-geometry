# Pre-registration: Atari Pong via Offline Behavior Cloning

**Filed:** 2026-04-17  
**Branch:** `exp/rl-pong-bc`  
**Status:** Pre-registered (locked before any runs)

## Question

Does borrowed geometry transfer to reactive RL policies?  Pong is the
canonical reactive task: discrete state (128-byte RAM), discrete actions (6),
no planning required.  If the framework's discrete-sequential narrowing
extends to RL action selection, frozen Gemma should match or beat a
from-scratch model of equivalent capacity on Pong.

## Design

### Data

- **Environment:** `ALE/Pong-ram-v5` (RAM observations, 128 bytes)
- **Collection:** Mixed-quality offline trajectories from ball-tracking
  heuristic (70%) + random policy (30%).  ~1M transitions total.
- **Framing:** Decision-Transformer-style sequences of
  (return-to-go, state) → action.  Context length K = 30 timesteps.
- **State encoding:** 128 RAM bytes normalised to [0, 1], plus 1
  return-to-go channel normalised by max return (21).  input_dim = 129.
- **Action:** Cross-entropy loss over 6 discrete actions.
- **Train/eval split:** Deterministic seeded sampling; eval uses held-out
  seed offsets.

### Architectures (5 conditions, single seed)

| ID | Backbone | Interface | Trainable |
|----|----------|-----------|-----------|
| A5_pong | Frozen Gemma L24-29 | FiLM + NTM + linear | ~6.8M |
| A0_pong | LSTM 864 | NTM + linear | ~6.2M |
| MT_pong | MiniTransformer 4L×768H | linear | ~30M |
| A7_pong | Frozen Gemma L24-29 | linear | ~700K |
| MTAP_pong | GemmaMultiTap L24-29 (learned layer mixing) | linear | ~700K |

**MTAP_pong** addresses the "single-tap extraction confound" raised in §5
analysis: the standard pipeline reads only L29's output.  MTAP learns a
softmax-weighted mixture over all 6 intermediate layer outputs (L24–L29),
testing whether different layers carry different task-relevant features
for RL.  This is idea #2 (multi-layer concatenated tap) from the
architectural-exploitation analysis.

### Training

- 50k steps, AdamW lr = 3e-4, warmup 500, batch 32, grad_clip 10.
- Train on K = 30 (fixed context window).
- Eval lengths: K = 30 (in-dist), K = 100, K = 500 (OOD).

### Evaluation

- **Primary:** 100-episode rollout in real Pong environment.
  Metric = average game score.
- **Secondary:** Action-prediction accuracy on held-out trajectories.
- **Length generalisation:** Accuracy at K = 30, 100, 500.

## Pre-registered predictions (locked)

1. **A5_pong score within 2× of A0_pong** — substrate is at least
   competitive on reactive RL.
2. **A5_pong outperforms A0_pong on length-OOD accuracy (K=100, K=500)** —
   the near-OOD-concentration property (§3) extends to RL trajectories.
3. **MT_pong ties or beats A5_pong on in-dist score** — task is well within
   from-scratch transformer reach.  Interesting result = if A5 exceeds MT,
   which would be a clear borrowed-geometry advantage in RL.
4. **A7_pong scores within seed variance of A5_pong** — minimality extends
   to RL (consistent with 113K result on copy/AR).
5. **MTAP_pong's learned alpha weights concentrate on L27-L29** — consistent
   with prior finding that deeper layers carry more task-relevant features.
   If alpha distributes evenly, multi-layer extraction helps.

## Decision criteria

| Metric | Cracks ceiling | Neutral | Fails |
|--------|---------------|---------|-------|
| A5 avg score | > A0 score | within 2× of A0 | < 0.5× A0 |
| A5 K=500 acc | > A0 K=500 acc | within 10% | < A0 |
| MTAP vs A7 | MTAP > A7 by 10%+ | tied | MTAP < A7 |

## Outputs

- Configs: `configs/POL_*.yaml`
- Results: `results/POL_*/42/metrics.json`
- Rollout eval: `results/POL_*/42/rollout.json`
- Final report: `experiments/reports/2026-04-XX-pong-bc.md`
- PR title: "RL: Atari Pong via offline BC — borrowed geometry transfers (or doesn't)"
