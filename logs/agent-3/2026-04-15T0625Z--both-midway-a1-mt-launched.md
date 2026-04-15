# 2026-04-15T06:25Z — frozen_both midway, A1 mini-transformer launched

**3 parallel runs on GH200 .115. GPU 36 GB / 99% / ~50°C.**

## `exp/A5_frozen_both_s42` @ step 16k

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.001 | **0.163** | 0.262 | 0.365 | 0.399 | 0.428 | 0.453 |

Baseline A5 s42 FINAL L30 was 0.137. frozen_both_s42 at step 16k is already at L30=0.163 — projecting to ~0.14-0.15 at step 50k. **Full freeze of both NTM heads does NOT break A5 length gen.**

ETA 50k: ~2.3 h from 06:25Z → finish ~08:45Z.

## `exp/A5_frozen_both_s1337` @ step 9k

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.001 | 0.077 | 0.272 | 0.360 | 0.442 | 0.461 | 0.484 | 0.492 |

Also learning cleanly. L30=0.272 at step 8k. Baseline A5 s1337 final was 0.303, best ≈ 0.22. On the same trajectory as the single-head freezes.

ETA: ~3 h (finish ~09:25Z).

## `exp/A1_mini_transformer_s42` — JUST LAUNCHED

A1 redesign. Replaces the plain `IdentityBackbone` (which was stuck at L20=0.44 in the original A1 runs) with a randomly-initialized 2-layer trainable transformer encoder.

Architecture (`MiniTransformerBackbone` in src/backbone.py):
- `nn.TransformerEncoder` of 2 × `TransformerEncoderLayer`
- d_model=512, nhead=8, dim_feedforward=2048, activation=gelu, norm_first=True, dropout=0
- Causal attention mask in forward (NTM copy is left-to-right)

Config:
- hidden_dim 512 (smaller than Gemma's 5376 — no stats_matcher needed since random init has no reference manifold)
- adapter on, instrument on, seed 42, 50k steps
- **6.91 M trainable params** — matches A5's ~6M adapter budget for fair capacity comparison

Smoke-tested locally: forward works, loss = 0.72 initial, bit_err = 0.47 at init (random). Pushed at commit `a5f6b0e`.

Launch on GH200: tmux `A1_mini_transformer_s42`, worktree `~/bg-a1-mt`.

### What this experiment decides

- **If A1_mini_transformer beats or matches A5** on length gen: pretraining is unnecessary; any trainable transformer of comparable capacity forms the substrate.
- **If A1_mini_transformer stays stuck like original A1** (~0.44 L20): pretraining is essential; the random transformer cannot form the substrate even with full trainable capacity.
- **Intermediate**: A1_mt masters training range but fails OOD length gen — in that case the pretrained-geometry signal is real but modest.

## GPU occupancy

| run | VRAM | model params |
|---|---|---|
| frozen_both_s42 | ~17.5 GB | 2.93 B (Gemma frozen) + 6 M (trainable) |
| frozen_both_s1337 | ~17.5 GB | same |
| A1_mini_transformer_s42 | ~1.2 GB | 6.91 M (all trainable) |
| total | ~36 GB / 96 GB | |

60 GB headroom. Could queue a 4th run but we are already at the self-imposed 3-parallel cap. Stay at 3.

## Next wakeup

30 min (1800s). By then:
- frozen_both_s42: step ~22k (mid-OOD signal solidifies)
- frozen_both_s1337: step ~15k (past the seed-1337-specific slow phase)
- A1_mini_transformer_s42: step ~7k (first 2 eval windows, see if it masters training range or gets stuck)

Verify no crashes, check A1_mt progression, commit any partial observations.

## Primary-agent activity

Primary pushed `faed25a primary log: smooth-sharp final (no-op confirmed), assoc_recall replicates 7-27x at n=2, seed sweep launched (101,202,303,404)`. Primary is running a 4-seed sweep for A5 assoc_recall on H100. Doesn't affect my frozen-both + A1_mt track. No collision.
