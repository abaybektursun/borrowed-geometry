# 2026-04-15T02:01Z — agent-3 autonomous start

**Box**: ubuntu@192.222.50.115 (GH200 96 GB, aarch64)
**User**: away, asked for autonomous experiment orchestration, "do not waste GPU"
**Guardrail**: only touch my own box + my own branches. No overlap with primary (H100) or fork (GH200 .71).

## Running right now

- `exp/A5_frozen_rh_s42` — step ~500+, loss 0.38, tmux `A5_frozen_rh_s42` on 192.222.50.115, ETA ~2.5 h to 50k, ~11.6 GB VRAM, 35% util.

## Plan for next 3 runs (launch in parallel)

Goal: saturate GH200. GPU is at 35% with 1 run — there is room for 2-3 more heavies before memory pressure.

1. **`exp/A5_frozen_rh_s1337`** — seed variance for frozen-read. Same code as `exp/A5_frozen_rh_s42`, config only differs on `seed` + `out_dir`.
2. **`exp/A5_frozen_wh_s42`** — freeze **write** head (mirror of frozen-read). Requires 1-line code change adding `freeze_write_head` knob. If frozen_wh succeeds → both heads are redundant. If frozen_wh fails and frozen_rh succeeds → write side is load-bearing, story is "write-head-only NTM".
3. **`exp/A5_frozen_wh_s1337`** — seed variance for frozen-write.

All 4 branches are unique to me. No primary/fork overlap.

## Queued after these (post-4-run batch)

- `exp/A1_arch_variant_s42` — A1 identity baseline stuck at ~0.44 L20 in both seeds. Try small 2-layer random-init transformer as backbone instead of pure identity. Tests "what's the minimum trainable substrate".
- `exp/A5_stats_recal_s42` — recalibrate stats matcher on 1000+ tokens (current 287). Sanity rerun of A5 to measure how much the calibration corpus matters.

Post-queue decision gate: after the 4 frozen_{rh,wh} runs finish, write a summary log with numbers and update the backlog based on signal.

## Operating rules (this autonomous session)

1. Commit every action to main in a `logs/agent-3/<timestamp>--<slug>.md` file. Push immediately.
2. Branch per experiment. `git push -u origin exp/<id>` is the claim.
3. Never touch H100 or GH200 `.71` — those belong to frozen primary/fork agents.
4. Never launch more than 4 parallel runs on GH200 without verifying GPU+VRAM headroom.
5. If a run NaNs / crashes: log it, `git push origin exp/<id>` anyway so the branch history is preserved, move on.
6. ScheduleWakeup every ~20-30 min to check progress, launch next run when a slot frees.
