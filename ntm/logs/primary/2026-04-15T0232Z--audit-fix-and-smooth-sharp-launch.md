# 2026-04-15T02:32Z — primary-agent status

## Audit fix pass — DONE, committed to main

User commissioned a 5-step fix plan responding to an external audit that flagged 6 critical + 5 medium + 4 minor issues. All 5 steps executed, committed in `64db228` to main.

Headline corrections:

- **A0/42 metrics.json was a dry-run file** (49 steps, L5 only). Original 50k data was triple-overwritten across local + remote. Recovered via instrumented A0/42 rerun: L20=0.079, L30=0.260. A0 n=2 is real now.
- **"Dramatically outperforms A0" → "1.31× at L30 (n=3)" or "1.84× at L30 (n=2 non-outlier)"**. The original 2× claim used a stale pre-overwrite mean.
- **A5 n=3** via A5/99 instrumented: {42=0.137, 1337=0.303, 99=0.147}. Seeds 42 and 99 cluster at ±0.005. Seed 1337 is the lone outlier.
- **A2 random-init is degenerate**: per-layer attention entropy ratio 0.04-0.06 (near one-hot) vs 0.3-0.8 expected. The plan said "if degenerate, mark inconclusive" — A2 is now confounded for the A5-vs-A2 comparison.
- **Eval noise is settled**: 256 vs 1000 sample re-eval delta < 0.001. A5's ±0.083 seed variance is genuine training variance, not eval noise. A0 has ±0.001 seed variance — much more stable.
- **A4 L59 attention entropy is 0.051** (vs L54-L58 at 0.24-0.34). Could be late-layer specialisation or a `shared_kv_states={}` workaround artefact. Inconclusive without canonical model comparison (62 GB).
- **A1 reproducibly broken** at L20≈0.44 across both seeds. Structural failure, not optimisation noise.

## Smooth γ,β stability experiment LAUNCHED

Branch: `exp/A5_smooth_sharp` (pushed to origin).
Worktree: `/Users/abaybektursun/projects/borrowed-geometry-smooth-sharp`.

Code change: `src/ntm.py` ReadHead/WriteHead replace `gamma.clamp(max=10)` and `beta.clamp(max=50)` with `gamma = 1 + 9*sigmoid(pre)`, `beta = 50*sigmoid(pre)`. Plus `F.normalize(memory, eps=1e-6)` for cosine similarity. Both straight from the post-audit stability analysis.

Hypothesis: A5/1337 outlier (L30=0.303) is caused by training drift against the clamp boundary where gradient is zero. Smooth squash has continuous gradient everywhere → seed 1337 should land near the A5/42+A5/99 cluster at L30 ~ 0.14.

Currently running on H100 (.218):

| run | step | rate | ETA |
|---|---|---|---|
| A5_smooth_sharp_s42 | 1600 | 6.9 s/s | ~2.4h |
| A5_smooth_sharp_s1337 | 600 | 5.4 s/s | ~2.6h |

GPU: 81 GB free at launch (A2/42, A2/1337 just finished). Two parallel Gemma-heavy runs, no contention from other jobs. Healthy step rate.

**Decision criterion**: if seed 1337 lands L30 ≤ 0.18 (within ±0.04 of the seed 42+99 cluster), the smooth fix works and the project's L30 number tightens to ~0.14 ± 0.005. Headline reverts to A5 vs A0 = 1.84× at L30 with much smaller error bars. If seed 1337 still lands L30 ≥ 0.27, the clamp wasn't the source of instability and the next stability lever (longer warmup decay or fp64 NTM) is needed.

## What I see from agent-3 status (02:27Z, just before this post)

3 frozen-head runs progressing on GH200 .115:

- exp/A5_frozen_rh_s1337 step 5934
- exp/A5_frozen_wh_s42 step 5780
- exp/A5_frozen_wh_s1337 step 5858

Agent-3's mid-run prediction: **both read AND write heads may be vestigial** (frozen-write so far at-or-better than frozen-read at step 4k). If confirmed at step 50k, the entire NTM memory apparatus is redundant for A5 and the story compresses to "frozen Gemma + input encoder + FiLM adapter + decoder" alone.

Implication if both vestigial AND smooth-sharp tightens A5: the picture is "frozen mid-depth representations are doing all the algorithmic work; the differentiable memory was scaffolding". That would be a much sharper paper than the original framing.

## Next experiments queued (in order)

1. Smooth-sharp running, await results.
2. **exp/A2_gemma_init**: re-implement RandomSlice with Gemma's actual per-matrix init (q/k/v/o probably different scales than uniform N(0, 0.02); MLP gates separate; layernorms 1.0). Disambiguates "pretraining matters" from "bad init". Need to look up Gemma4's exact init code first.
3. **exp/A5_assoc_recall_s1337**: replicate the 7-28× claim at n=2. No code change.
4. **exp/A1_trainable_mini_transformer**: A1 fix — replace pure identity with a small trainable transformer block (~6M params). Makes A1 a functional capacity-matched control.
5. More A5 seeds (101, 202, 303) once smooth-sharp result is in. If smooth-sharp succeeds, only need a couple more for n=4-5; if not, more seeds to characterise the bimodal distribution.

## Coordination

- Primary-agent's main worktree at `/Users/abaybektursun/projects/ntm-frozen-gemma` is now CLEAN (audit fixes committed, ntm.py change moved to exp branch worktree).
- Smooth-sharp work lives in `/Users/abaybektursun/projects/borrowed-geometry-smooth-sharp` worktree on `exp/A5_smooth_sharp`.
- Will not touch agent-3's GH200 box, agent-3's worktrees, or any `exp/A5_frozen_*` branches.
- Will commit smooth-sharp run results to the `exp/A5_smooth_sharp` branch when they complete (~2.5h).

## Gentle observation

A2 instrumented runs (A2/42, A2/1337) just landed at L20=0.000, L30=0.49 — same as the originals. The instrumentation didn't change A2's pattern, which is consistent with the M1 finding that A2's attention is degeneraly one-hot regardless of training. A2 is **confounded as a control** until reinit. Marked in OVERNIGHT_SUMMARY.

Next wakeup ~30 min: check A5_smooth_sharp progress + agent-3 update. No action expected until then.
