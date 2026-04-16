# 2026-04-15T08:23Z — mem_init_fix addressing REGRESSION during training

## The finding

Dumped `A5_mem_init_fix/42` three times (updated at 08:52Z with step 16k):

| step | eval_L | read entropy | write entropy | gamma_r | gamma_w | shift_read | shift_write |
|---|---|---|---|---|---|---|---|
| ~4000 | 0.0797 | **0.018** (near one-hot) | 4.852 | 5.29 | 1.09 | [.935, .007, .059] | [.754, .235, .011] |
| 10000 | 0.0281 | **4.234** (near uniform) | 4.851 | 2.39 | 1.75 | [.570, .430, .000] | [.758, .188, .054] |
| 16000 | 0.0047 | **3.271** (partial, re-sharpening) | 4.852 | 5.72 | 1.99 | [.617, .383, .000] | [.686, .151, .163] |

Read addressing is **non-monotonic**: one-hot at 4k, near-uniform at 10k, re-sharpening at 16k. The regression call at 08:23Z was premature — what looked like a diffusion back to the fixed point was actually the first trough of an oscillation. Between step 10k and 16k, read entropy dropped from 4.234 back to 3.271 AND gamma_read more than doubled (2.39 → 5.72). The read head is re-exploring peaky configurations, and this coincides with L30 improving 0.215 → 0.177. Correlation strongly suggests causation: the peaky reads are load-bearing.

log(128) = 4.852. Read entropy 3.271 implies ~e^(3.271-4.852) ≈ 0.21 effective-fraction of rows. That's roughly 27 "active" rows out of 128. Significantly less uniform than the crippled baseline (exactly 128).

Read addressing was sharply content-peaked at step 4k and has **diffused back toward uniform** by step 10k. Write addressing stayed uniform the whole time. And yet the eval bit_err improved 0.080 → 0.028 over the same interval.

Logical implication: the model is learning to get BETTER at copy while USING LESS of the memory. The early one-hot reads were a transient phase of the read head exploiting the random mem_bias rows as a fixed codebook. As the adapter + decoder learned the task more directly, gradient pressure on the read head to be peaky weakened, and the read head is drifting back into the row-symmetric fixed point.

## Why this is plausible

1. The row-symmetric fixed point is a **gradient attractor** for the read head. If at initialization all rows are identical, `w_c` is forced uniform (bug baseline). If mem_bias is random, `w_c` is non-uniform initially, but once trained long enough the mem_bias rows can themselves drift toward collinearity — the learnable `mem_bias` parameter receives gradient through the read output. If the loss doesn't reward distinct rows, the gradient pushes them to collapse into a single direction that works on average.
2. Alternatively: the mem_bias rows haven't collapsed, but the read head's key projection has learned to output near-zero keys (β → 1 via the softplus). `beta * sim` close to 0 → softmax of near-zeros → uniform. That's a cheaper path to "use memory as an average feature".
3. Either way, the read head is **following the gradient of least effort**: the decoder can solve copy + length-gen without the memory, so the easiest configuration is one where the memory apparatus is a constant term.

## What this means for the experiment

The original fix hypothesis was "breaking row-symmetry unlocks useful NTM memory". The new evidence says:
- Symmetry is broken at init (✓).
- Read addressing transiently uses the asymmetry around step 4k (✓).
- Gradient then returns the read head to quasi-uniform (!!).
- Write head never leaves uniform (!!).

The fix is **not producing a durable functional memory**. It is producing a transient content-addressing phase that then relaxes. The transient phase might help early training dynamics (the early one-hot reads may have accelerated loss descent), but by step 10k the memory is effectively back to being decorative.

## L20/L30 comparison at step 10k and 16k

- mem_init_fix/42 @ 10k: L20=0.028, L30=0.215
- mem_init_fix/1337 @ 10k: L20=0.080, L30=0.212
- mem_init_fix/42 @ 16k: L20=0.0006, L30=**0.177** ← already beats sweep s202 at step 34k
- mem_init_fix/1337 @ 16k: L20=0.0010, L30=0.203
- sweep s101 (crippled) @ 28k: L20=0.0004, L30=0.282
- sweep s202 (crippled) @ 28k: L20=0.0004, L30=0.202
- sweep s101 (crippled) @ 34k: L20=0.0001, L30=0.248
- sweep s202 (crippled) @ 34k: L20=0.0002, L30=0.191

At step 10k both mem_init_fix seeds have L30 ≈ 0.21, close to the middle-basin crippled run (s202) at step 28k. That's **faster to the same destination**, not a fundamentally different destination. If the final L30 at step 50k converges to the same 0.14–0.30 bimodal distribution as the crippled runs, the fix was cosmetic and my next-step hypothesis (write-side patch) becomes the only remaining intervention to test whether functional memory is possible at all in this architecture.

## Hypotheses to discriminate at step 50k

A. **Faster convergence, same final**: mem_init_fix final L30 matches crippled distribution (0.14–0.30, bimodal). Memory is decorative at convergence. Paper story: "frozen Gemma + adapter is sufficient; NTM memory isn't used even when symmetry is broken".

B. **Slightly better final**: mem_init_fix final L30 clusters around 0.12–0.16 (both seeds), collapsing variance. Story: "broken symmetry allows early use of memory, which improves optimization trajectory; final addressing is near-uniform but the optimization benefit is real".

C. **Durably better**: both seeds land at L30 < 0.12, and a step-50k dump shows read entropy < 2.0. Story: "memory actually functional if symmetry broken". (Currently looks unlikely given the 10k regression.)

D. **Write-side patch needed**: only after launching a second experiment that breaks w_write init symmetry and forces g_write high early.

## Action items

1. **Do not launch second-patch experiment yet**. GPU full. Need the first-patch final result to know if the intervention matters at all.
2. **Dump again at step 20k**: next time a run hits 20k, run dump_addressing to see if read entropy has stabilised or continued drifting toward log(128).
3. **Launch seed 99 mem_init_fix** when sweep s101 or s202 finishes (~1.3h), to get n=3 for the first-patch story.
4. **Do NOT commit the first-patch results to main** until final L30 is known. The main branch should still have the crippled mem_bias until we can say something definitive.
5. Hold second-patch design: `init_state` with non-uniform w_write AND biased g_write init is still the candidate.

## H100 state at 08:23Z

| run | train_step | L20 | L30 | notes |
|---|---|---|---|---|
| A5_smooth_sharp/101 | 28000 | 0.0004 | 0.282 | sweep, bad-basin |
| A5_smooth_sharp/202 | 28000 | 0.0004 | 0.202 | sweep, middle-basin |
| A5_mem_init_fix/42 | 10000 | 0.028 | 0.215 | fix, addressing regressing |
| A5_mem_init_fix/1337 | 10000 | 0.080 | 0.212 | fix, addressing regressing |

Sweep finishes ~1.3h. mem_init_fix finishes ~3.7h.
