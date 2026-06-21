# Distributed-Control vs Policy-Fragility (matched-norm null) — REPORT

**Spec:** `research/2026-05-28_fragility_null_spec.md`
**Run:** B200, torch 2.12.0/cu130. Branch `exp/fragility-null`. Inference-only
(fixed policy + perturbations). n_start_states=50 (paired by env seed), n_draws=3.

## Verdict: **DISTRIBUTED CONTROL**

At matched magnitude ‖head_h(s)‖ at the residual locus, removing the **real**
head's direction crashes cube success, but a **random** direction of the same
norm does not:

| | mean over 32 L26 heads |
|---|---|
| drop_ablate (remove real head) | **0.148** |
| drop_random (matched-norm random) | **−0.075** |
| paired diff (ablate − random), p | +0.223, **p = 0.000** |
| base success | 50% (loads OK; fig17 baseline 63%/30ep) |

The pre-registered selectivity ratio is **degenerate** here (mean drop_random ≤ 0
⇒ ratio = −1.96, ill-defined): a matched-norm random perturbation does not reduce
success at all, so FRAGILITY (which requires random to hurt ~equally) is
impossible. The verdict rests on the rule's robust clause — **paired ablate−random
> 0 at p<0.05** (p=0.000) — → DISTRIBUTED CONTROL. (Edge case not in the spec;
flagged transparently, not silently reclassified.)

## Dose-response (F4) — the policy is NOT brittle

Random-perturbation success-drop vs norm (×‖head‖), 3 sample heads (top/median/
bottom by fig17 C): ~0 drop at 0.5–1×, only **0.16–0.20 at 2×**, **0.50 at 5×**.
A matched (1×) random perturbation barely dents success; you need 2–5× to hurt.
No steep early drop ⇒ not fragility — direction carries control, not magnitude.

## Cross-check (F5) — ablation arm reproduces fig17

ρ(drop_ablate, fig17 C) = **0.625** — the ablation arm here reproduces the prior
rollout-ablation ranking (§6.4 sanity ✓). The ablate operation (subtract head h's
o_proj contribution) is identical to fig17's head-slice zeroing.

## Gate / anchors (GATE S3, fail-fast before the sweep)

zero-perturbation drop = 0.000 (pairing exact, deterministic); 5×-random drop =
0.50 (locus effective); base = 50% (sane). PASS. Per-head persisted incrementally
(no paid rollouts discarded).

## Reconciliation — the trilogy's "diffuse" is GENUINE distributed control

The three prior probes found cube head-importance diffuse (destroy-direction
global-fight; head-ablation PR≈30/32; horizon DISTRIBUTED_ACROSS_HORIZON). The
open question was whether "diffuse" meant **distributed control** or **policy
fragility** (any matched perturbation crashes it). This matched-norm null answers
**distributed control**: removing a head's *specific learned direction* hurts
(across many heads), while a random direction of identical magnitude does not. So:
control is carried by **many heads, each via a specific direction, in a broad
manifold** — not localized to named heads, and not mere magnitude-brittleness.
This also re-reads horizon's "one head ≈ zeroing all attention": that was the
long-horizon saturation ceiling, not direction-insensitivity. Coheres with
destroy-direction's *structured* global fight.

## Next program (pre-registered, §1)

DISTRIBUTED CONTROL is real → next probe its **geometric structure**: is the set
of control-carrying head directions a low-rank subspace in activation space?

## Honest limits

Single cube checkpoint (L26 s1337), n_start=50 with env-reset starts (not
dataset-state-set); scene not run (optional); selectivity ratio degenerate (random
doesn't hurt) so the verdict leans on the paired test (which the rule includes).
The distributed-control conclusion is robust (p=0.000, dose-response, fig17 ρ).
