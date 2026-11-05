# DEPTHOPEN — closeout

**The answer: the gate is not what stands between the action expert and the depth grid.** Across three arms
that differ only in how much of the depth prefix reaches the expert — a gate of **0.018**, a gate of **0.5**,
and **no gate at all** — shuffling all 100 depth cells moves the action by **0.000963, 0.001122, 0.001037**
in the checkpoint's own normalized action units. Paired on the same 40 held-out frames, the largest of those
differences is **+0.000077 [+0.000028, +0.000170]** (no gate against 0.018): about **8 %** of a quantity that
is itself **0.6 %** of what re-sampling the sampler's own noise does. A 55× change in how much depth arrives
changes essentially nothing about how much the action depends on what the depth says.

**And the gate is set, not learned.** After 2,600 steps at identical data, steps and seed, the control's 36
biases sit at −4.0 to within **0.00123** and the treatment's at 0.0 to within **3.4e-05**. Neither moves. The
released checkpoint's 1.8 %-open channel — which POSTCHECK could only record as "the bias never moved" — is a
property of `--action_expert_depth_gate_init_bias`, not of training.

Both statements are about arms trained on **10,400 samples**, about 31× fewer than the released fine-tune's
320,000, and **none of these arms can do LIBERO**: the control scores **0 of 200** standard episodes. What
that costs is set out below, and it is most of the study's second question.

## The arms and what each one measured

| arm | gate | init bias | code noise | trained gate | standard LIBERO |
|---|---|---|---|---|---|
| A0 | per layer | −4.0 | 0.10 | 0.017974 … 0.018008 | **0 / 200** |
| A3 | per layer | **0.0** | 0.00 | **0.499996 … 0.500008** | **0 / 200** |
| A4 | **none** | — | 0.10 | no gate tensors | not run |
| A1, A2 | per layer | 0.0 / −4.0 | 0.10 / 0.00 | cut — see amendment A4 | — |

## The battery, same 40 frames, same seeds, same edits

Medians over frames of |Δ| in normalized pre-clip action units:

| edit | A0 (0.018) | A3 (0.5) | A4 (no gate) |
|---|---|---|---|
| identity replay (G-inject) | 0.000000 | 0.000000 | 0.000000 |
| **shuffle all 100 cells** | **0.000963** | **0.001122** | **0.001037** |
| one code everywhere | 0.004737 | 0.003806 | 0.003954 |
| remove the depth prefix | 0.021700 (gate → 0) | 0.022691 (gate → 0) | 0.009437 (**no depth block**) |
| seed floor — re-sample the noise | 0.187285 | 0.175484 | 0.190191 |
| RGB ceiling — another task's image | 0.170582 | 0.154942 | 0.174986 |
| depth share of cross-attention | 0.1441 | 0.1462 | not measurable |

Paired differences on the shuffle, the one edit that is the identical operation in all three arms:

| pair | difference | 95 % interval | |
|---|---|---|---|
| A3 − A0 (0.5 against 0.018) | +0.000103 | [−0.0000031, +0.00031] | covers zero |
| A4 − A0 (no gate against 0.018) | +0.000077 | [+0.000028, +0.000170] | excludes zero |
| A4 − A3 (no gate against 0.5) | −0.000011 | [−0.00017, +0.000095] | covers zero |

**`remove` is not comparable across A4.** For A0 and A3 it forces the gate to 0, leaving the depth block's
tokens in the sequence carrying nothing; for A4, which has no gate, it sets
`enable_depth_reasoning=False` and no depth block is emitted at all. That A0 and A3 move more (0.022 against
0.0094) says a zeroed-but-present prefix perturbs the expert more than an absent one — a fact about sequence
structure, not about depth content.

**The constant grid runs the wrong way for the gate story too:** the most closed arm responds most (A0
0.00474, A4 0.00395, A3 0.00381).

## What the instrument refused to decide, and why that is the right answer

SPEC §5 requires an arm's RGB ceiling to be at least 3× its seed floor before rule 1 may ask whether the arm
reads the grid. **All three arms fail that clause, and not marginally**: the seed floor is *larger* than the
ceiling in every arm (0.187 vs 0.171, 0.175 vs 0.155, 0.190 vs 0.175). Re-sampling the sampler moves these
policies more than showing them a different task's image, so nothing downstream of the image can be resolved
as a fraction of it. Rule 1 returns **`no room`** three times and rule 2 returns
**`undecidable: no arm has room`**.

That is the pre-registered branch. It is also why the headline above is a **paired** comparison in absolute
units rather than a ratio: pairing needs no margin.

**H_better is cancelled.** Its endpoint is the camera-dimension difference against A0, and a difference
between two policies that fail every episode is not a robustness measurement. G-known asked for at least 8 of
10 on LIBERO-Object; A0 returned **0 of 10**, and **0 of 50 in each of the four suites**. A3 returned the
same: **0 of 200**, 0 of 50 per suite. The two arms fail identically, which is the one thing the R4 row can
say — the treatment is no worse than the control, at a floor where "no worse" carries no information.

**The doubling clause is spent too.** Amendment A3 allowed one doubling: a diagnostic A0 trained to 5,200
steps scored 0 of the 6 LIBERO-Object tasks its run completed, and its gate bias median sat at −4.000002 —
twice the training moved the worst of 36 layers from 0.00123 to 0.00184. At that rate the bias would need on
the order of ten million steps to reach 0.

## The two reference rows, which stand on their own

The released `MolmoAct2-Think-LIBERO`, one trial per task on 200-task samples drawn once by seed and
stratified across LIBERO-plus's five difficulty levels:

| dimension | success | by level (1 → 5) |
|---|---|---|
| **camera viewpoint** | **67.5 % [60.7, 73.6]** (135/200) | 88 / 84 / 76 / 72 / 38 % |
| **object layout** | **86.5 % [81.1, 90.5]** (173/200) | 87 / 92 / 90 / 85 / 76 % |

LIBERO-plus publishes camera numbers for π₀ (13.8 %), π₀-Fast (65.1 %), OpenVLA-OFT (56.4 %) and OpenVLA-OFT
after mixed fine-tuning (92.8 %), and **no MolmoAct number existed on either dimension**. Their denominator
is the full task set (1,599 camera tasks) and ours is a 200-task proportional sample, so these estimate the
same quantity with a ±7-point interval rather than reproducing their protocol. The ordering — viewpoint much
harder than layout — matches what the benchmark reports across models.

## What this means for the makers' decision

§1 named the decision: if opening the gate makes the policy read the grid, a one-line recipe change is worth
the 4.4× inference cost of depth. What the study supports:

1. **The flag decides the gate.** Training moves it in neither direction, so a maker who wants the channel
   open must set `--action_expert_depth_gate_init_bias=0`; nothing later in the recipe will open it.
2. **Opening it is not sufficient.** At this scale, 55× more depth reaching the expert changed nothing
   measurable about the action's dependence on the grid. If the gate were the only thing in the way, it would
   have.
3. **What remains open** is whether that holds for a policy that can do the task. Answering it needs a budget
   within a factor of a few of the release's 320k samples — and the instrument to use is the paired
   comparison, because the ratio rule needs a policy whose action depends on its image more than on its own
   sampler. That precondition is now a measured quantity rather than an assumption.

## Limits, stated rather than buried

- **Scale.** 10,400 samples per arm against 320,000, on one L40S rather than eight GPUs. No arm is compared
  with the released checkpoint anywhere in this document.
- **One seed.** §2 allowed two if timing permitted; it did not. §8's threat "arm differences may be seed
  noise" stands, and it is why the headline rests on a paired within-frame comparison rather than on a
  between-arm rate.
- **A1 and A2 were cut**, in the order amendment A4 pre-registered, when g6e capacity became the binding
  constraint. They separate the two ingredients only if the first two arms differ, and they do not.
- **A4's R3 is cancelled.** The attention probe hooks the depth-gate entry point and an arm with no gate
  never calls it. POSTCHECK's `n2_base` failed the same way; measuring attention on a gate-less checkpoint
  needs a probe hooked to the depth-token mask, which neither study has built.
- **Two SPEC clauses were replaced by realized-update readings** (amendment A6): the trainer sends per-step
  loss to W&B only, and under FSDP the per-parameter gradient hooks never fire. Both replacements are weights
  diffs, which is what the repository asks for anyway.
- **Every sample carried the depth prefix** (amendment A5, `--style_robot_action=0.0`), which is not the
  makers' published sample mix. It applies identically to all arms.
- **The released checkpoint's camera row ran once, not twice.** §9's runbook asks for it twice so the
  run-to-run flip rate can be banked; g6e capacity was short through the retry window and the second run
  never launched. Nothing here depends on it — rule 3 is the only consumer and rule 2 stopped before it —
  but the claim is recorded as CANCELLED in `CLAIMS.md` rather than dropped.
- **The realized gate was recovered after the fact.** The arm job read the battery's diagnostics for it and
  the value lives on the per-call records, so `realized_gate_on_frames` is null in every arm's
  `metrics.json`. It is recomputed from the banked records in `results/realized_gate_on_frames.json` — A0
  median **0.017951**, A3 median **0.500048** — and the job is fixed for later runs.

## Provenance

Frozen at `depthopen-freeze-1` before any arm readout existed. Amendments A1–A7 are in `JOURNAL.md`, each
with its reason and dated before the affected cell ran. The claims record is `CLAIMS.md`. Every number here
appears in `results/RESULTS.md` beside the `metrics.json` it came from, the rules that produced the verdicts
are `infra/pg/depthopen_rules.py` — gated on planted numbers in both directions before the arms ran — and the
paired comparisons are `results/paired_*.json` from `scripts/depthopen_paired.py`.

**Two traps for anyone re-deriving these numbers.** `r3_rows_<arm>.json` holds a **2,000-row sample** of the
7,200 attention calls the probe recorded; the R3 medians in `metrics.json` use all of them, and re-deriving
A0's from the sample alone gives 0.1398 rather than 0.1441. And three counts of "the depth positions" appear
in this lineage for three different things: **100** grid codes, **102** generated tokens in the depth block
(100 codes plus the two delimiters), and **103** key/value positions the attention probe sees. They are not
interchangeable.

An independent model checked every load-bearing number in this document against the artifacts, recomputing
rule 1 for all three arms, the paired shuffle differences with its own bootstrap, and both Wilson intervals
on the reference rows. It confirmed all of them and raised three provenance gaps, all three of which are
fixed above: the stale claims record, the unbanked flip rate, and the capped R3 sample.
