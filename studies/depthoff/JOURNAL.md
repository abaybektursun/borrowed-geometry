# DEPTHOFF — journal

## 2026-09-10 — the question, the audit, and the freeze

**Why this study.** DEPTHANCHOR and POSTCHECK both measured that `MolmoAct2-Think-LIBERO`'s action expert
does not read its depth grid, in *action-delta* terms. Neither measured whether the policy still completes
tasks with the pathway switched off. That is the sentence a deployer and a maker both want, and it is the
one sentence this lineage could not say.

**Already-done audit, before any compute.** Every prior closed-loop measurement on this checkpoint:

| cell | artifact | number | why it does not answer this |
|---|---|---|---|
| DEPTHANCHOR C-normal | `depthanchor/results/loop/*` | 40/40 | reference only |
| DEPTHANCHOR C-shuffle | same | 39/40 | shuffle, not removal — and offline, removal moves the action **73×** more than shuffle |
| DEPTHANCHOR C-fresh | same | 39/40 | no edit at all; part of the noise floor story |
| DEPTHANCHOR offline `gate0` | `results/gates/1` | removal = 1.66× the seed floor | action delta, not success |
| POSTCHECK P3 | `postcheck/results/p3` | shuffle/ceiling 0.00146, m 0.1887 | SPEC §7 excluded closed-loop counts by design |
| DEPTHOPEN r4 | `depthopen/results/r4/*` | 0/200, both arms | our own arms cannot do the task |

So a depth-**removal** closed-loop arm has never been run on the released checkpoint. DEPTHANCHOR also
records its own limit — *"four suites at ceiling can only refuse a collapse"* — and a **run-to-run flip rate
of 4 of 54 (7.4 % [2.9, 17.6])** between two runs of the identical configuration. Any equivalence claim has
to clear that floor, which is why ON2 exists.

**Two checks against the live artifacts** (both unchanged since our scans, so both notes stay live):
`allenai/MolmoAct2-Think-LIBERO` is at `593d25fcd3150e38eb05812fc3f9adb02927ec83`, last modified
2026-05-23, and its config still reads `action_expert_depth_gate: true`, `_per_layer: true`,
`_init_bias: -4.0`. The dataset is at `fe3ead447f44c0ea950396360b304cc2fb6be8f8`, last modified
2026-05-10, with **379** files `file-000` … `file-378` — confirming the correction from 2026-09-09 against
the live listing rather than only against our re-scan.

**Three defects the frozen rules' planted cases caught before any GPU ran**, each now a regression test in
`depthoff_rules.selftest()` (21 planted branches, all green):

1. A paired bootstrap on perfectly concordant data returns `[0, 0]` at **any** n — 12 pairs and 12,000 look
   identical — so the bootstrap's own width cannot be the power check. The Wilson upper bound on the
   discordance rate can: 24.2 points at 0 of 12, 1.9 at 0 of 200.
2. Testing power **before** decisiveness called a clear 20-point loss `underpowered`. Loss and gain are now
   checked first; a decisive interval is decisive whatever its width.
3. Using `max()` of the bootstrap width and the discordance bound threw away a valid equivalence result at
   10 evenly-split discordant pairs — 3.1 points of real uncertainty against a 9.8-point bound. The bound
   now applies only where the bootstrap degenerates (`n_discordant <= 1`).

**And the offline gate caught the design fact that matters most.** At 50 paired episodes — one suite's worth
— even perfect agreement leaves a **7.1-point** bound, wider than the frozen 5-point margin. So **no
per-suite job can decide this question**; the verdict is only readable on the pooled 200. That is why
`scripts/depthoff_report.py` exists, why the job's own summary field is read as progress rather than as an
answer, and why the report labels per-suite rates `NOT_A_VERDICT`. Had the four jobs each printed their own
verdict and nobody pooled them, the study would have reported four `underpowered` arms and concluded
nothing.

**Power, computed before the run.** Half-width is `1.96 × 100 × sqrt(d)/n` points. At n = 200 the design
decides the 5-point margin up to **25 discordant pairs (12.5 %)**; at 30 it cannot. DEPTHANCHOR's 7.4 %
point estimate is comfortable, its 17.6 % upper end is not — hence the pre-registered single extension to
init states 5–9 (400 pairs, covering 26 %) if rule 1 returns `underpowered`.

Frozen at `depthoff-freeze-1`, commit `78d2675e`, with the rules, the job, the offline gate and the critic
brief all in the tree before the first rollout.

**The calibration ON must reproduce**, pulled from DEPTHANCHOR's banked rollouts before ours land:

| suite | DEPTHANCHOR C-normal | published |
|---|---|---|
| libero_spatial | 10/10 | 98.4 |
| libero_object | 10/10 | 100 |
| libero_goal | 10/10 | 98.0 |
| libero_10 | 20/20 | 96.6 |
| **pooled** | **50/50 = 100 %** | ~98.25 |

DEPTHANCHOR ran **initial state 0 only**, one episode per task. We run states 0–4, which samples harder
starts, so ON is expected slightly below 100 % rather than at it. The G-instrument floor of 90 % has room
for that without being loose enough to pass a broken loop.

**Rules swept across the effect-size range before unblinding**, to check no branch is degenerate at the
noise floor we expect. With a perfectly deterministic floor (`d_null` = 0) and n = 200: 3 flips → `no_loss`,
8 flips → `inconclusive`, 15 flips → `inconclusive`, 40 flips → `loss`. The worry that a deterministic floor
would make any single flip read as a real effect was checked and is unfounded — the bootstrap's lower bound
sits at exactly 0 for small counts, so `excludes_zero` stays false. No amendment needed.

### 2026-09-11 — rule 3's strict branch fires on ZERO, and is NOT amended

Recorded **while `libero_10` was still running**, at 187 of 200 pairs, so the decision is on record before the
final numbers exist.

Rule 3 requires rule 1 `no_loss` **and** rule 2 `within_noise_floor`. ZERO has come in with rule 1 =
`no_loss` (+1.07 pts, interval [−2.14, +4.28], comfortably inside the frozen ±5) but rule 2 = `real_effect`
(10 flips against the ON-vs-ON2 floor's 4). So rule 3 returns **`inconclusive`**.

**Before unblinding I predicted this branch might be too strict**, tested it, and left it alone because the
planted small-flip case came out `no_loss` (the bootstrap's lower bound sits at 0 for small counts). It is now
firing on real data. **The frozen rule stands and is not being amended** — amending rule 3 after seeing which
branch ZERO landed in is exactly the post-hoc rule-shaping the freeze exists to prevent, and `CLAUDE.md` is
explicit that a rule found wrong afterwards gets a dated exploratory deviation while the frozen rule still
decides the headline.

So the headline for ZERO is `inconclusive`. Reported alongside it, labelled as the rule's own components
rather than as a competing verdict: ZERO is **equivalent on the success rate within the frozen margin** and
**distinguishable from a re-run at the level of individual episode flips**. Both halves are true and the
frozen label is the conservative summary of them. A future study wanting a finer label should register
`no_loss_small_effect` in its own spec, before its data.

### Operations

First launch attempt refused: `InsufficientInstanceCapacity` on all of `g6e.2xlarge`, `g6e.4xlarge` and
`g6e.8xlarge`. Exactly what DEPTHOPEN's handoff predicted — capacity, not cost, is the binding constraint.
`g5` is not a fallback: the card's own recipe loads this checkpoint in **fp32**, 22.6 GB of weights, which an
A10G's 24 GB cannot hold.

**A misleading error worth recording.** Widening the fallback list to `g6e.12xlarge` and `g6e.16xlarge` made
the next attempt report `VcpuLimitExceeded` — with *nothing running*. Those types need 48 and 64 vCPU against
a 32-vCPU G quota, so they can never launch, and because the launcher reported only the *last* error their
quota failure masked what the smaller types had actually said. Fixed twice over: the type list now contains
only types that fit the quota (`g6e.2xlarge` 8, `g6e.4xlarge` 16, `g6e.xlarge` 4), and the launcher counts
every distinct reason rather than the first.

With quota-valid types, capacity appeared immediately. All four suites launched inside four minutes:

| suite | instance | attempt |
|---|---|---|
| libero_object | `i-0399a508f3328c44b` | 1 |
| libero_spatial | `i-06d49ce08055d9caa` | 1 |
| libero_goal | `i-074e22b8008c6e5f9` | 1 |
| libero_10 | `i-05c95e5531e147226` | 2 (first refused on capacity) |

4 × `g6e.2xlarge` = 32 vCPU, exactly the quota ceiling, so the four-suite plan uses the whole budget and
nothing else can run beside it.

Measured rollout rates once running: **20–27 s** for the three 220-step suites (≈1.5 h each) and **69 s** for
`libero_10` at its 520-step horizon (≈3.8 h), against budgets of 240–420 min. Comfortable.

**A sequencing mistake, recorded because the timing happened to save it.** `depthoff_loop` runs the paired
conditions first and the BROKEN positive control last. That is backwards: G-control's *absence* cancels every
equivalence verdict in the study (rule 3 → `cancelled_control`), so it is the single highest-value-per-rollout
cell and should run **first**. `libero_object` needs ~93 min of its 300-min budget, so the margin is wide and
nothing was lost — but had capacity forced a shorter budget, the study would have spent four instances on 800
paired rollouts and then been unable to read any of them. The general rule for next time: **order cells by
what their absence cancels, not by what the narrative order is.** DEPTHOPEN ordered by "which measurement
decides the question", which is close but not the same thing.

## 2026-09-11 — instrument checks from the first banked episodes

Read before any outcome tally, in the order SPEC §7 fixes.

- **The first-GPU known number lands.** ON completes `libero_object/0/ep0` in 128 steps, 13 calls,
  `check_success` true — consistent with DEPTHANCHOR's 10/10 on this suite.
- **The trained scalar is where two prior studies said it is, now confirmed live in the closed loop:**
  realized **0.017944** against sigmoid(−4.0) = 0.017986, a difference of 4e-5. POSTCHECK read that from the
  safetensors; this is the running model applying it.
- **ON2 was bit-identical to ON on the first episode — and that generalised WRONGLY.** On 19 pairs, ON and
  ON2 match step counts in only **6** of them (median absolute difference 2 steps, max 44). The in-process
  loop is **not** deterministic. The conclusion drawn from the single episode — "any flip a removal arm
  produces is causal rather than noise" — **does not follow**, and is retracted here. This is precisely why
  ON2 is a measured control rather than an assumption, and it is a clean instance of the repo's second
  failure mode: one episode is not a sample.
  What IS true at this point: **success** agrees on every pair so far (0 discordant of 18), while
  **trajectories** diverge. So the loop is outcome-stable and path-unstable, and rule 2's floor is doing real
  work.
- **ZERO took effect**: realized scalar exactly **0.000000** (claim Z-1). It also takes **more steps** than
  ON — 145 against 128, 147 against 132 — while still completing. The trajectory moves even where the outcome
  does not, which is why R5 is in the spec and why a binary-only readout would have missed it.
- **Claim N-1 was wrong as pre-registered, and corrected the same hour.** It expected NOGEN's realized scalar
  to be null. NOGEN reports **0.017934**: the gate head still computes a value from pooled NON-depth states
  and simply has no depth positions to multiply it into. The scalar is not evidence about NOGEN in either
  direction. The evidence that the depth block is absent is `n_short_grid_calls == calls` — **13 of 13**
  against **0** for ON. Both `CLAIMS.md` and the critic brief now read that instead; left unfixed, the brief
  would have had the critic chase a defect that does not exist.
- **An ordering confound in the cost measurement, found the same way.** ON runs first in every episode and
  absorbs warm-up: 47 s against ON2's 26 s for bit-identical work. Quoting the depth-block cost as ON ÷ NOGEN
  would have inflated it — and that figure is precisely the one this study exists to put an artifact under.
  The headline is now ON2 ÷ NOGEN, with both reported and an `ordering_contaminated` flag at 10 %.
