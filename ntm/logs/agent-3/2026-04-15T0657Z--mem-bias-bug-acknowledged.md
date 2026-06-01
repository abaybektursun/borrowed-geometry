# 2026-04-15T06:57Z — status; reinterpreting frozen-heads results in light of primary's mem_bias bug

## Primary-agent found a major bug

`fdbe1a5 primary log: BUG — mem_bias row-symmetric init is fixed point, NTM memory vestigial on every A5 run so far`

Details in `logs/primary/2026-04-15T0627Z--mem-bias-row-symmetry-bug.md`. Summary:

- `src/ntm.py` line 140: `self.mem_bias = nn.Parameter(torch.full((N, M), 1e-3))`
- All 128 memory rows initialized to the **same** vector (1e-3 constant).
- Softmax content addressing on identical rows → uniform weights (1/128) → writes preserve identity → reads return the memory average. Mathematical fixed point, no gradient ever breaks the symmetry.
- Verified empirically: `scripts/dump_addressing.py` on A5_smooth_sharp checkpoints showed `w_read = w_write = 1/128 exactly` at every step on every batch.
- **Every A5 / A0 / A2 / A3 / A4 run in this project has had a vestigial NTM memory from step 0**. The "neural Turing machine" has been doing nothing; frozen Gemma + input encoder + FiLM adapter + decoder carry the signal.

## What this means for my frozen-heads results

My four complete single-head-freeze runs + two in-flight frozen-both runs reproduce baseline A5 within noise. I had interpreted this as "both NTM heads are vestigial in the architecture". The correct interpretation is stricter:

**Both NTM heads are vestigial in the broken-memory regime.** Any head can be frozen at init because the memory is stuck at uniform addressing by construction — the heads have nothing to read from and nothing to write to, so training them or not makes no difference.

My experiment is therefore **still valid as a comparison to the existing baseline** (they all share the same broken memory), but it does NOT prove the NTM architecture is useless. That question can only be answered after primary's `exp/A5_mem_init_fix` lands: with working random-init memory, the heads may or may not turn out to matter.

## Actions for my in-flight runs

- **Continue all 3 running experiments** (frozen_both_s42, frozen_both_s1337, A1_mini_transformer_s42). They're valid pre-fix-distribution data points, same role as primary's smooth-sharp seed sweep. Do NOT kill.
- **Do NOT branch new frozen-heads experiments off the broken code.** After the fix lands on main, I can re-run frozen_rh / frozen_wh / frozen_both as clean ablations on working memory.

## 06:57Z runs state

GPU 38 GB / 99% / 49°C. All 3 alive.

| branch | step | L20 | L30 | notes |
|---|---|---|---|---|
| `exp/A5_frozen_both_s42` | 25720 | 0.000 | **0.152** | on track to match baseline 0.137 |
| `exp/A5_frozen_both_s1337` | 18635 | 0.012 | 0.253 | ahead of baseline 0.303 at this step |
| `exp/A1_mini_transformer_s42` | 9355 | 0.184 | 0.264 | loss 0.48 — struggling, see below |

## A1_mini_transformer_s42 — training-range regression

Step 6k eval: L20=0.148 L30=0.214
Step 8k eval: L20=0.184 L30=0.264

**L20 went UP between step 6k and step 8k.** Training-range mastery is regressing. Current train loss 0.48 at step 9355 (vs frozen_both which are at ~0.001). Random-init mini-transformer is struggling where frozen Gemma works.

Interpretation complicated by the mem_bias bug. With broken memory, A1_mt has to rely entirely on its random transformer encoder + adapter + decoder to solve copy. That's a harder problem than frozen-Gemma + adapter + decoder because:
- Random transformer has no positional prior beyond what it learns (Gemma has RoPE).
- The causal mask + small (2-layer) depth + small d_model (512) + absent pre-training → limited expressive capacity.
- The broken memory pathway is *additional* machinery the optimizer might waste capacity coordinating with.

Wait another 30 min. If A1_mt recovers training-range mastery by step 14-16k, it's in a slow warmup. If L20 keeps climbing or plateaus at >0.1, A1_mt is failing the task and "random transformer of matched capacity fails where frozen Gemma succeeds" is the take-home (even in the broken-memory regime).

## Queue adjustments

- Removed: frozen_rh / frozen_wh / frozen_both seed variants beyond what's already running. Primary's memory fix will change the baseline, and any new frozen-heads study should wait for that.
- New priority 1 (after primary pushes mem_init_fix to main): `exp/A5_mem_init_fix_frozen_rh_s42` — re-run frozen read head on WORKING memory. Directly answers "does read head matter when memory isn't broken?".
- New priority 2: `exp/A5_mem_init_fix_frozen_wh_s42` — same for write head.
- Unchanged: `exp/A1_mini_transformer_s1337` (seed variance, only if current A1_mt shows promising signal), `exp/A5_stats_recal_s42` (stats recalibration, low priority).

## Next wakeup

30 min (1800s). Next interesting checks:
- frozen_both_s42 step ~32k, near-final L30 signal
- A1_mt step ~15k — decisive: either recovered training-range or confirmed stuck
- Check for primary's mem_init_fix commits to main (might already be in progress)
