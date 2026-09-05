# 2026-04-15T13:10Z — deeper A1_mt step 32k, L60 matches frozen Gemma at peak

## Trajectory (step 26k-32k)

| eval step | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 26000 | 0.010 | 0.154 | 0.337 | 0.480 | 0.494 | 0.494 | 0.494 |
| **28000** | 0.026 | **0.086** | **0.144** | **0.346** | 0.425 | 0.468 | 0.485 |
| 30000 | 0.147 | 0.198 | 0.228 | 0.444 | 0.488 | 0.486 | 0.486 |
| 32000 | 0.107 | 0.339 | 0.439 | 0.488 | 0.490 | 0.493 | 0.494 |

Step 28k is the new peak. Step 30k+ oscillated back out. Same basin-oscillation pattern as 2-layer A1_mt.

## Step 28k peak vs baseline A5 s42 final

| metric | baseline A5 s42 | deeper @ step 28k |
|---|---|---|
| L20 | 0.000 | 0.026 (~tied) |
| L30 | 0.137 | **0.086** (deeper better, Δ=0.051) |
| L40 | 0.234 | **0.144** (deeper better, Δ=0.090) |
| L60 | 0.339 | 0.346 (~tied!) |
| L80 | n/a | 0.425 |
| L100 | n/a | 0.468 |
| L120 | 0.437 | 0.485 (deeper worse, Δ=0.048) |

**At step 28k, deeper A1_mt matches or beats frozen Gemma at L20-L60 simultaneously.** L120 is still random.

The crossover from "trainable wins" to "frozen wins" has shifted from L40 (with 2-layer) to **between L60 and L80** (with 4-layer). Capacity matters: more capacity → trainable transformer matches pretrained backbone further out.

## What this means for the paper

The original claim was "pretraining provides geometric substrate for length gen". Refined to "pretraining helps deep OOD generalisation". After deeper-A1_mt: refine again to:

**"Pretraining advantage in copy-task length-generalisation is real but emerges only at extreme OOD (≥4-5× training max). Below that, matched-capacity random transformers reach equivalent performance, and a 13M-parameter random transformer matches frozen Gemma 4 31B + adapter at L60 = 3× training max."**

That's a much smaller and more defensible claim. The "frozen geometric substrate" framing is unnecessary; the only persistent gap is at extreme extrapolation.

Importantly: this is a one-task one-seed observation. Need n=2 seeds + harder tasks (assoc_recall, repeat_copy) before the claim is stable.

## Open questions

1. **Does deeper_s42 stabilise in the good basin like 2-layer did?** 2-layer stabilised at step 38k+. Deeper has hit step 32k now, basin is bouncy. If it stabilises, final L60 might also approach 0.346 cleanly.
2. **Seed variance for the deeper architecture?** Need deeper_s1337.
3. **Does the L120 advantage of frozen Gemma also disappear at higher capacity?** Would need an even bigger random transformer (e.g., 6-layer or wider) to test.

## Primary status

`exp/A5_mem_init_fix` still `088dfc3`. ~6.7 h stale.

## Next wakeup

1800s (30 min). Deeper at step ~43k by then, see if it stabilises in good basin or stays oscillating. Also consider launching deeper_s1337 in parallel for variance — but adding load would slow deeper_s42's clean trajectory measurement. Hold for now.
