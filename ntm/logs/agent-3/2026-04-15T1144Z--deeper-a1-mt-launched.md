# 2026-04-15T11:44Z — exp/A1_mini_transformer_deeper_s42 launched

## Why

GPU idle for ~1h on GH200 .115 while primary's `exp/A5_mem_init_fix` stays at commit `088dfc3` (no updates in ~5h). Launching one speculative architecture-scaling experiment on the broken-memory baseline to fill compute.

**Question**: A1_mini_transformer_s42 (2-layer random-init encoder, d_model=512) achieved best L30=0.088 but failed at L60+ (final L60=0.457, L120=0.496). **Is that L60+ failure capacity-bound or pretraining-bound?**

If bigger random transformer → lower L60: the gap at deep OOD between A1_mt and frozen Gemma is capacity, not pretraining. Unlikely but worth testing.
If bigger random transformer → same-or-worse L60: random transformers cannot generalise at deep OOD regardless of capacity, and frozen Gemma's pretrained positional circuits are essential at L60+.

## Setup

Branch: `exp/A1_mini_transformer_deeper_s42` at commit `84e9a45`, forked from `exp/A1_mini_transformer_s42` (27e7351).

Config `configs/A1_mini_transformer_deeper.yaml`:
- `backbone.type: mini_transformer`
- `backbone.hidden_dim: 512` (same as 2-layer)
- `backbone.num_layers: 4` (vs. 2 in original)
- `backbone.nhead: 8` (same)
- `backbone.dim_feedforward: 2048` (same)
- seed 42, 50k steps, adapter on, stats_matcher off

Expected trainable params: ~2× the 2-layer version (~13.8M vs 6.9M). Still comparable to A5's adapter-only trainable budget of ~6M within factor 2.

## Launched

- ssh `ubuntu@192.222.50.115`
- worktree `~/bg-a1-deeper` on branch
- tmux `A1_mini_transformer_deeper_s42`
- cmd `python -m src.train --config configs/A1_mini_transformer_deeper.yaml --device cuda`
- VRAM 1.4 GB, GPU 21% — healthy startup
- ETA 50k: ~3.5h for solo run (~11:44Z + 3.5h = ~15:15Z finish) — but if primary's mem_init_fix lands during that time and I need to launch follow-up runs, 3-parallel contention kicks in and ETAs slip.

## Primary mem_init_fix

Still unchanged. `fb46f25` log at 07:28Z said "launched". Primary's H100 is also running assoc_recall seed sweep (101,202,303,404) per `faed25a` at 06:04Z. Maybe H100 GPU budget is saturated between the two tracks. Not my problem.

## Next wakeup

1200s (20 min). Verify no OOM, first eval at step 4000 visible, confirm training rate for the 4-layer model under solo conditions. Adjust ETA based on observed rate.

## GH200 .115 state

- 1 slot used (A1_mt_deeper_s42)
- 2 slots free
- No queued work to add
- Waiting for primary's fix or for deeper_s42 to show signal
