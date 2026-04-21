# Pre-Registration: D4RL Offline RL via Frozen Gemma Decision Transformer

**Date:** 2026-04-19
**Author:** Agent 2
**Branch:** `exp/extract-d4rl-decision-transformer`

## Hypothesis

Decision Transformer (Chen et al. 2021) frames offline RL as sequence
modeling: predict next action conditioned on return-to-go, state, and past
actions. DT uses a from-scratch 3-layer GPT-2 body (~1M trainable params).

Our mechanism analysis (PR #19) shows frozen Gemma L24-29 provides TxtCopy,
Induction, and PrevToken primitives. DT's pattern — completing (R, s, a)
sequences — is structurally similar to copy/induction tasks where frozen
Gemma excels.

**Prediction:** frozen Gemma L24-29 replaces DT's GPT-2 body, matching or
exceeding DT performance at ~20x fewer trainable params.

## Architecture

```
Input: last K=20 timesteps of (return-to-go r_t, state s_t, action a_t) triples
       → interleaved sequence of 3K=60 tokens

Modality embeddings (all trainable):
  r_embed:  Linear(1, 5376)         — scalar return-to-go → Gemma hidden dim
  s_embed:  Linear(D_s, 5376)       — state up-projected (dim preservation)
  a_embed:  Linear(D_a, 5376)       — action up-projected
  pos_embed: Embedding(3*K, 5376)   — position in interleaved stream

Forward:
  tokens = interleave(r_embed(r), s_embed(s), a_embed(a)) + pos_embed
  tokens = stats_matcher(tokens)     — calibrate to L24 text distribution
  h = frozen_gemma_L24_29(tokens)    — [B, 60, 5376]
  a_pred = action_head(h[:, 2::3])   — predict at action positions
  loss = MSE(a_pred, a_true)
```

### Trainable param counts

| Env | D_s | D_a | r_embed | s_embed | a_embed | pos_embed | action_head | stats_matcher | Total |
|-----|-----|-----|---------|---------|---------|-----------|-------------|---------------|-------|
| HalfCheetah | 17 | 6 | 10.8K | 96.8K | 37.6K | 322.6K | 32.3K | 10.8K | ~511K |
| Hopper | 11 | 3 | 10.8K | 64.5K | 19.1K | 322.6K | 16.1K | 10.8K | ~444K |
| Walker2d | 17 | 6 | 10.8K | 96.8K | 37.6K | 322.6K | 32.3K | 10.8K | ~511K |

DT baseline: ~1.2M params (3-layer GPT-2, hidden=128, heads=1).

## Environments

Three MuJoCo locomotion tasks, `medium-v2` datasets (1M transitions each):

| Env | Dataset | D_s | D_a | Max episode | Dataset size |
|-----|---------|-----|-----|-------------|-------------|
| HalfCheetah-v4 | halfcheetah-medium-v2 | 17 | 6 | 1000 | 1M |
| Hopper-v4 | hopper-medium-v2 | 11 | 3 | 1000 | 1M |
| Walker2d-v4 | walker2d-medium-v2 | 17 | 6 | 1000 | 1M |

## Training protocol

- **Iterations:** 100K
- **Batch size:** 64
- **Context length K:** 20
- **Optimizer:** AdamW, lr=1e-4, weight_decay=1e-4 (DT defaults)
- **LR schedule:** linear warmup 10K steps, then flat
- **Loss:** MSE on action predictions
- **Seeds:** {42, 1337} per env (6 runs total)
- **State normalization:** per-dataset mean/std
- **Eval frequency:** every 10K iterations
- **Eval protocol:** 10 online rollouts, target return = env-specific
  (halfcheetah=6000, hopper=3600, walker2d=5000, per DT paper)

## Published baselines (verbatim from papers)

Normalized scores from Chen et al. 2021 (DT) and Kostrikov et al. 2021 (IQL):

| Env | BC | DT | CQL | IQL |
|-----|-----|-----|-----|-----|
| halfcheetah-medium-v2 | 42.6 | 42.6 | 44.0 | 47.4 |
| hopper-medium-v2 | 52.9 | 67.6 | 58.5 | 66.3 |
| walker2d-medium-v2 | 63.9 | 74.0 | 72.5 | 78.3 |

## Pre-registered scenarios

**A — Positive transfer (30%):** Gemma-DT matches or exceeds DT on ≥2/3 envs
at ~2x fewer trainable params. Text-pretraining provides useful inductive
bias for (R,s,a) pattern completion.

**B — Neutral (25%):** Matches DT within 10% relative. Param efficiency
without clear quality win. Publishable but modest.

**C — Hurts (30%):** Worse than BC on ≥1 env. Continuous-action boundary
extends beyond chaotic regression (PR #22) to RL policy learning. Frozen
geometry actively interferes with continuous control.

**D — Mixed (15%):** Wins on some envs, loses on others. Substrate
portability remains task-dependent.

**My bet: C at 30%.** The continuous-action MSE loss is fundamentally
different from discrete token prediction. Reservoir benchmarks (PR #22)
showed Gemma ≈ ESN on continuous regression tasks. RL adds a sequence-
modeling framing, but the output is still continuous. If this works, it
would meaningfully extend the known boundary.

## Interpretation plan

- **Scenario A/B:** Frozen geometry transfers to RL. Paper gains a strong
  new positive result. Follow up with AntMaze (navigation) and Kitchen
  (manipulation) to test breadth.
- **Scenario C:** Continuous-action boundary confirmed beyond regression.
  Narrows practical-transfer claim. Try discretized-action variant as
  follow-up (bin actions into 256 tokens).
- **Scenario D:** Substrate portability is env-dependent. Investigate which
  env features predict success (state dim, action dim, reward density).

## Differences from spec

1. Using H100 (81GB) instead of GH200 (Agent 1 occupying GH200).
   Gemma slice ~6GB + MuJoCo is CPU-side. Fits easily.
2. Running as Agent 2 (next free slot).
3. Downloading HDF5 datasets directly instead of `d4rl` package
   (avoids mujoco_py dependency hell).
4. Using gymnasium v4 envs + modern mujoco bindings.
