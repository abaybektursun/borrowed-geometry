# Cross-Seed Control-Subspace Convergence — REPORT

**Spec:** `research/2026-05-28_control_subspace_convergence_spec.md`
**Run:** B200, torch 2.12.0/cu130. Branch `exp/control-subspace`. Inference + autograd
(π-Jacobian); NO training. 5 cube L26 frozen-GemmaIQL seeds. d=5376, k_common=54.

## Verdict: **DIVERGENT**

The Jacobian control subspace is **validated and low-rank**, yet seeds do **not**
converge on a shared one. Each successful seed reads a **different** low-rank
subspace of the frozen substrate.

## The metric is real (GATE S5 PASS) — control is low-rank & direction-specific

On the highest-success seed (s42, intact 80% in-harness), projecting H onto the
**complement of U_s** during rollout vs a **matched-rank random** subspace:

| k removed | 5 | 10 | 20 | 50 | 54 |
|---|---|---|---|---|---|
| remove **U_s** (control) | **0.80** | 0.80 | 0.80 | 0.80 | 0.80 |
| remove random k-subspace | −0.07 | −0.03 | −0.07 | −0.06 | +0.01 |

Removing as few as the **top-5** of 5376 π-sensitivity directions crashes success
80%→0%; a random subspace of identical rank is harmless. **control_rank = 5**;
0-dim anchor drop = 0.000 (pairing exact). The subspace is genuinely the control
object, and it is strikingly low-rank.

## …but the subspaces DIVERGE across seeds (the §1 fork)

Overlap = (1/k)‖U_s^T U_t‖_F² at k_common=54 (chance = k/d = **0.0100**):

| | overlap | × chance |
|---|---|---|
| within-HIGH {42,1337,101} | **0.0158** | 1.6× |
| within-LOW {99,2024} | 0.0156 | 1.6× |
| HIGH–LOW | 0.0159 | 1.6× |

within_high / high_low = **0.99** — high seeds share a subspace **no more than they
share with low seeds**. The full overlap matrix is flat (~0.015, all pairs); no
high–high block. **Consensus subspace dim = 0** (top average-projector eigenvalue
0.48 < 0.7 threshold): there is **no direction all high seeds read**.

Pre-registered rule: within_high (1.6× chance) ≤ 2× chance → **DIVERGENT**.

**k-sensitivity (robust).** At k = 5/10/20/50/54/100/200 the picture is identical:
within_high 1.6–2.4× chance, within_high ≈ high_low (no high/low separation),
consensus dim = 0 throughout. Divergence is not a k artifact — it holds even in the
top-5 *dominant* control directions.

**Variance link:** consensus_alignment = 0 for every seed (no consensus to align
to), so "variance = alignment" is falsified. Effective control rank k_eff =
67/53/51/54/62 (seeds 42/1337/101/99/2024) — **no** "high-success ⇒ lower-rank"
trend (the best seed s42 has the *highest* k_eff).

## Reconciliation — what "distributed" actually meant

The four prior probes found cube control **distributed, direction-specific, not
crystallized, not fragile**. This probe sharpens it: each seed's control is indeed
**direction-specific and low-rank** (validation), but the low-rank subspaces are
**mutually near-orthogonal**. So "distributed" is **not** "distributed within a
shared substrate-given subspace." The frozen substrate supports **many distinct
low-rank control solutions**; training picks one roughly arbitrarily. The seed
variance (24–96%) reflects **solution multiplicity**, not alignment with a
privileged borrowed-geometry direction. There is **no single borrowed-geometry
control subspace** to decode.

## Next program (pre-registered, §1 DIVERGENT branch)

Control is constructed per-seed → **reframe the "what is the borrowed geometry"
question**: the substrate's contribution is its *capacity* to host many low-rank
control readouts, not a specific subspace. (Do NOT decode a consensus subspace —
there is none.)

## Honest limits

- **5 seeds, not 6** — spec-prose seed 7 is absent from the volume; HIGH=3, LOW=2.
- **Recorded-success discrepancy (flagged).** Verified `best_eval.json`
  best_success_rate (42→96, 1337→88, 101→60, 99→38, 2024→24) **differs** from the
  spec-prose MPS numbers (74/26/8/56/86/42). Per baseline discipline + spec §2/§3
  we used the **verified** values; this **flips** the prose's HIGH/LOW membership
  (s2024 86→24 ⇒ LOW; s1337 26→88 ⇒ HIGH). DIVERGENT is membership-robust: the
  overlap matrix is flat for *all* pairs, so no split would yield a high–high block.
- **π-Jacobian only** (V/Q optional, not run); **validation on 1 seed** (s42), per
  spec. ckpt-trap degrades absolute rollout success (s42 80% vs best_eval 96%), but
  the U_s-vs-random contrast is a within-harness paired comparison → robust.
- Linear (local-Jacobian) subspace; a curved shared manifold could align where
  linear subspaces don't — but GATE S5 confirms the linear subspace **is** the
  operative control object, so this is the correct test.
