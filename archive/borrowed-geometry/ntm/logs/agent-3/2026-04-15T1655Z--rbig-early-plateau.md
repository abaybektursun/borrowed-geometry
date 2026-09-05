# 2026-04-15T16:55Z — Rbig_s42 shows early plateau, A5_control_s42 near finish

## Rbig_s42 — preliminary, step 6720 (after ~22 min training)

| eval step | L10 | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|---|
| 4000 | 0.301 | 0.369 | 0.406 | 0.421 | 0.443 | 0.469 |
| 6000 | 0.298 | 0.376 | 0.409 | 0.422 | 0.453 | 0.480 |

L20 went 0.369 → 0.376 (not monotone decreasing). Train loss 0.61, barely moving from 0.69 init. **Same plateau pattern as Rsmall/Rmid.** 

**Rbig (101 M frozen random) is not breaking the capacity plateau.** It's tracking exactly the same trajectory as the smaller R variants at this early stage. Given Rsmall (14M) and Rmid (50M) both ended at L20 ≈ 0.32, Rbig's final L20 is likely in the same band (0.29-0.33 range, given 7× more params gives minor improvement at best).

## The 3-point capacity sweep answer is forming

| backbone params | L20 (s42 final / current) |
|---|---|
| 14 M (Rsmall_s42, final) | 0.317 |
| 50 M (Rmid_s42, final) | 0.322 |
| 101 M (Rbig_s42, step 6k early) | 0.376 (projected ~0.30 final) |

The curve is **flat across 7× capacity range**. Capacity is not binding.

Combined with A5_control_s42 at L20 = 0.001 (same protocol, pretrained weights), the headline answer is becoming:

**At the matched-capacity frozen-random protocol with stats_matcher off, random-init transformers — even up to 101 M params — do not reach frozen Gemma performance at any eval length, including the training range L20. The gap at L20 is ~300×. A5_control dominates at every length tested.**

## Rsmall_s1337 — tracking s42 early trajectory

| eval step | L10 | L20 | L30 |
|---|---|---|---|
| 4000 | 0.333 | 0.389 | 0.418 |
| 6000 | 0.330 | 0.385 | 0.414 |

Matching Rsmall_s42 at equivalent step (0.354 / 0.388 / 0.396 at step 6k for s42 — slight noise). **Seed 1337 will land in the same plateau.**

## A5_control_s42 — ~10 min to finish

Step 46474 at 16:55Z. L30 stable at 0.148, L20=0.0 mastered. ~3500 steps remaining = ~10 min. **ETA finish ~17:05Z.**

When it lands: free slot → launch Rmid_s1337.

## Primary

Still `088dfc3` on mem_init_fix. ~10.5 h stale.

## Next wakeup

600s (10 min). Catches A5_control_s42 finish + commit + Rmid_s1337 launch. Rbig and Rsmall_s1337 continue mid-training.
