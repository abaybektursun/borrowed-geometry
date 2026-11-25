# DEPTHANCHOR closeout — the depth prefix is a passenger

**MolmoAct2-Think-LIBERO's action expert does not read its own depth grid as a map, and barely reads it at
all: shuffling all 100 depth cells moves the action by 0.00087 of what swapping the image does, against a
frozen margin of 0.11.** The label the pre-registered rules assign is **H_epi**, on 120 frames and
**5,040 scored edit records** from 6,698 model calls, and the closed loop confirms it on all four LIBERO
suites over 280 rollouts. The whole study, including the preflight and the exploratory addendum, is 17,297
model calls.

Read `results/RESULTS.md` for every number with its artifact; this document says what they mean and what
they do not.

## What was manipulated, and through what

The checkpoint emits 100 depth tokens — a 10×10 grid, one of 128 learned codes per cell — between
`<depth_start>` and `<depth_end>`, and the action expert then integrates a flow-matching field conditioned on
the VLM's keys and values for the prompt **plus that depth prefix**. The paper calls the grid "an
interpretable intermediate prediction"; the model card recommends it for safety monitoring; neither reports
an ablation of it.

Edits went through the checkpoint's own released adaptive-depth path, never a hook: with the cached image
identical to the current one, every 32×32 patch matches at cosine 1.0 and the released code replays the
supplied grid token by token. Verified in the banked samples rather than inferred: every call's prefix is 102
tokens — `<depth_start>`, exactly 100 ids in `[153985, 154113)`, `<depth_end>` — and the codes equal the
requested grid element for element on all ten banked extremes (claim D-20).

## The five numbers that decide it

All in the primary unit: mean |Δ| over 10 chunk steps and the 6 normalized continuous action dimensions,
captured **before** the released code clips to [−1, 1], each edit against the identity replay of the model's
own grid on the same frame. Every column below is a **median over the 120 frames of a per-frame quantity** —
never a ratio of two medians, which is a different and larger number.

| what was done to the depth prefix | Δ | ÷ that frame's RGB swap | ÷ that frame's seed floor |
|---|---|---|---|
| re-sample the flow noise (7 seeds) — the floor | 0.01439 | 0.0415 | 1 |
| swap in another task's image — the spec's ceiling | 0.38523 | 1 | **24.09** |
| **remove the prefix entirely** (the gate forced to 0) | 0.02283 | 0.0637 | **1.66** |
| the gate forced to 1 — the prefix un-gated | 0.00654 | 0.0181 | 0.45 |
| **shuffle all 100 cells** (8 permutations) | 0.000307 | **0.000868** | **0.022** |
| **set every cell to the median-depth code** | 0.001005 | 0.00276 | 0.069 |
| count-matched random cells | 0.000094 | 0.000264 | 0.007 |

The frozen margin is `m` = 0.1102, the 95th percentile over frames of floor ÷ ceiling. Every whole-prefix
manipulation is two orders of magnitude inside it, so rule 1 reads `not read` and the label is H_epi.

Two of those rows carry the argument. **Removing the entire depth channel moves the action 1.66 times the
flow sampler's own seed-to-seed variation** — the channel is narrow before anything is edited, which is what
G4b's `reduced` verdict records. And **rearranging the whole grid moves it 46 times less than that
re-sampling does** — the edits are a small fraction of a narrow channel.

## Why this is a result and not a failure to measure

The paired target-versus-background intervals have half-widths of 9.7e-06 to 1.7e-05, which is **0.0004 to
0.0007 of the depth-ablation ceiling**. The study resolves a difference two thousand times smaller than the
whole dynamic range of the channel it is probing (claim D-22). Nothing positive appears at that resolution:

- the paired target-minus-background contrast at |k| = 8 is −6.2e-06 [−2.0e-05, +5.5e-06];
- the §8 pivot — the primary spatial contrast, because G2 failed — needs both shift arms positive, and gets
  one covering zero (far, p = 0.947) and one significantly **negative** (near, −2.6e-05, p = 0.001);
- per-cell importance in the target cells is 0.116 [0.087, 0.128] against 0.120 expected from their count;
- and the closed loop: C-shuffle 39/40 against C-normal 40/40, with C-fresh — which applies no edit at all —
  also 39/40.

## The objection this study anticipated, and the measurement that closes it

The checkpoint gates the depth prefix: a per-layer sigmoid multiplies the keys and values at every depth
position before the expert attends to them, and training left it at its initialization — median **0.01799**
across 36 layers against sigmoid(−4.0) = 0.017986, with a spread of 0.0178 to 0.0183. So "not read" could
have been a fact about the gate rather than the prefix.

E1 (`ungated/1`, registered in SPEC §14 before its numbers existed) forced that gate to **1.0** for all 4,440
calls — 55× wider, verified at `gate_mean_values_seen == [1.0]`. The shuffle's effect grew **1.33×**, not 55×;
the constant grid's **shrank** to 0.76×; the paired target-minus-background at |k| = 8 became +4.0e-07
[−1.4e-05, +1.7e-05]. §14's pre-registered linear extrapolation was 0.048, still under the margin; the
measurement came in 42× below even that. **The gate is not what makes the prefix unread.**

## Predictive, novel, practical

**Predictive.** Three predictions were written before the artifacts existed and all three landed. P1: the
trained gate's median sigmoid below 0.20 — measured 0.01799, from weights alone. P2: G4b `reduced` or `fail`
— measured `reduced` at 1.66 [1.43, 1.93]. P3: the label is H_epi or H_gate, not H_geo — measured H_epi. The
one prediction that did not land as stated is inside H_epi's own column: the directional Spearman is −0.651
at p < 0.001, not ≈ 0. It is real, it is systematic, it tracks the size of the code change — and it is just as
large at background cells (null 0.678) as at target cells, so it is a perturbation response and not a
geometric read. The magnitude is what carries the label.

**Novel.** No prior work ablates this checkpoint's depth-token prefix through its own injection path with
matched controls, and the paper reports none. The general pattern — a decodable intermediate that is not
causally used — is established elsewhere, so this is a first careful instance for this model and this channel
rather than a new phenomenon.

**Practical.** Two things a builder can use. The model card's suggestion to monitor the depth map as a window
into the policy is unsupported for this checkpoint: the grid is a good depth map (Spearman 0.966 against the
pipeline that wrote its training targets) that the action expert does not act on, so watching it cannot tell
you what the policy will do. And the depth prefix costs 100 of the ~102 generated tokens per action and 4.7 s
per generating call against 0.87 s for a replayed one; a deployment that needs the depth map for a human can
compute it off the action path.

## What this does not say

- **Not that the grid is wrong.** It is a good depth map: G1 passes at 0.966 against a shuffled-bins bar of
  0.547, and on simulator frames the decoded grid correlates −0.969 with metric ground truth. The expert
  simply does not use it.
- **Not that no VLA uses depth tokens.** One checkpoint, one release, one task family.
- **Not that the closed loop is insensitive to depth in general.** Four suites at ceiling can only refuse a
  collapse: a Wilson interval separates from 10/10 at 4/10 per suite and 32/40 pooled, and two runs of the
  identical configuration flip 4 of 54 rollouts (7.4 % [2.9, 17.6]). A saturated suite also cannot separate
  "the policy never uses depth" from "these tasks do not require it"; the offline cells are what make the
  claim independent of task difficulty, because they measure the action rather than the outcome.
- **Not a claim about `k` ranks.** G2 failed: only 10 of 128 codes are separated from their ladder neighbours
  by more than the decoder's own placement noise, so "shift by 8 ranks" is undefined and §8's within-frame
  extreme swap carried the spatial and directional clauses (A20). The k-ladder numbers are reported and were
  never allowed to decide anything.

## What would change the answer

A checkpoint whose depth gate training actually moved; a task family where depth is load-bearing (occlusion,
containers, reaching past an obstacle) rather than a tabletop at a fixed camera; or a fine-tune that rewards
using the prefix. Each of those is a different experiment, and each would use this study's instruments
unchanged: the injection path, the matched depth-ablation ceiling, the seed floor, and the four measured
orientation conventions.

## Instruments, in one place

`results/INSTRUMENTS.md` — what every gate is against, the four orientation conventions and their margins,
why G1's null bar is 0.55 rather than 0, the token-by-token injection check, the closed-loop arms verified
from the banked films, and the interval calibration behind the statistics. `SPEC.md` §13 holds amendments
A0–A20, each with the code fact or the measurement that forced it; §14 holds the exploratory addendum.
`CLAIMS.md` is one line per load-bearing claim with its artifact.
