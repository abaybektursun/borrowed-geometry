# DEPTHOPEN — closeout

**The answer: opening the gate does not open the channel.** With the per-layer depth gate initialized at
0.5 instead of the released 0.018 — **28× more** of the depth prefix reaching the action expert — removing
that prefix entirely still moves the action by **0.0227** against the control's **0.0217**, a paired
difference of **+0.0026 with a 95 % interval of [−0.00053, +0.00428]** on the same 40 held-out frames.
Shuffling all 100 depth cells moves it 0.00112 against 0.00096, paired difference +0.00010, interval
[−0.0000031, +0.00031]. The expert's cross-attention on the depth positions is the same either way, 0.146
against 0.144, both about 0.85× uniform.

**And the gate is not learned — it is set.** After 2,600 steps at identical data, steps and seed, the
control's 36 biases sit at −4.0 to within **0.00123** and the treatment's at 0.0 to within **3.4e-05**.
Neither moves. So the released checkpoint's 1.8 %-open depth channel, which POSTCHECK could only record as
"the bias never moved", is a property of `--action_expert_depth_gate_init_bias`, not of training.

Both statements are about **arms trained on 10,400 samples**, roughly 31× fewer than the released
fine-tune's 320,000, and neither arm can do LIBERO: the control scores **0 of 200** standard episodes. What
that costs the study is set out under "What this study could not decide", and it is most of §1's second
question.

## The five arms, and what each says

| arm | gate | init bias | code noise | trained gate | what it shows |
|---|---|---|---|---|---|
| A0 | per layer | −4.0 | 0.10 | **0.017974 … 0.018008** | the released condition at our scale: the gate stays shut |
| A3 | per layer | **0.0** | 0.00 | **0.499996 … 0.500008** | the opened gate stays open — it does not drift closed |
| A4 | none | — | 0.10 | no gate | the prefix at full weight, the strongest form of the question |
| A1 | per layer | 0.0 | 0.10 | — | separates the two ingredients, if the first two differ |
| A2 | per layer | −4.0 | 0.00 | — | the same, from the other side |

## What was measured

| readout | A0 (gate 0.018) | A3 (gate 0.5) | paired difference [95 %] |
|---|---|---|---|
| identity replay (G-inject) | 1.2e-07 | 3.5e-06 | — |
| shuffle all 100 cells | 0.000963 | 0.001122 | +0.00010 [−0.0000031, +0.00031] |
| one code everywhere | 0.004737 | 0.003806 | **−0.00102 [−0.00123, −0.00068]** |
| remove the depth prefix | 0.021700 | 0.022691 | +0.00257 [−0.00053, +0.00428] |
| seed floor (re-sample the noise) | 0.187285 | 0.175484 | −0.01939 [−0.02429, −0.01035] |
| RGB ceiling (another task's image) | 0.170582 | 0.154942 | −0.00340 [−0.02710, +0.00942] |
| depth share of cross-attention | 0.1441 | 0.1462 | uniform would be 0.1700 |
| standard LIBERO, 200 episodes | 0 / 200 | — | — |

The only paired difference that excludes zero points **against** the treatment: with the gate open, a
constant grid perturbs the action *less*.

## What this study could not decide, and why the instrument said so

SPEC §6 rule 1 asks whether an arm's shuffle clears that arm's own margin, and §5 requires an arm's RGB
ceiling to be at least 3× its seed floor before that question may be asked. Both arms fail the room clause,
and not marginally: A0's seed floor is **0.187** against a ceiling of **0.171**, A3's **0.175** against
**0.155**. Re-sampling the sampler moves these policies more than showing them a different task's image, so
nothing downstream of the image can be resolved as a fraction of it. Rule 1 returns `no room` for both, and
rule 2 returns **`undecidable: no arm has room`**.

That is the pre-registered branch, not a surprise, and it is why the paired comparison above — same frames,
same seeds, same edits, absolute units — is the finding this budget supports.

**H_better is cancelled.** Its endpoint is the camera-dimension difference against A0, and a difference
between two policies that fail every episode is not a robustness measurement. G-known asked for at least 8
of 10 on LIBERO-Object and A0 returned 0.

## The reference row, which stands on its own

The released `MolmoAct2-Think-LIBERO` on LIBERO-plus's camera-viewpoint dimension, one trial per task on a
200-task sample drawn once by seed and stratified across the five levels:

**67.5 % [60.7, 73.6]** (135/200) — by level **88 / 84 / 76 / 72 / 38 %**, by suite spatial 76, goal 74,
object 71, libero_10 49.

LIBERO-plus publishes π₀ at 13.8 %, π₀-Fast at 65.1 %, OpenVLA-OFT at 56.4 % and OpenVLA-OFT after mixed
fine-tuning at 92.8 % on that dimension, and **no MolmoAct number existed**. Their denominator is the full
1,599-task camera set and ours is a 200-task proportional sample, so this estimates the same quantity with a
±7-point interval rather than reproducing their protocol exactly.

## What it means for the makers' decision

§1 named the decision: if opening the gate makes the policy read the grid, a one-line recipe change is worth
the 4.4× inference cost of depth. What the study can say:

1. **The flag decides the gate.** Training does not move it in either direction, so a maker who wants the
   channel open must set `--action_expert_depth_gate_init_bias=0`; nothing in the recipe will open it later.
2. **The gate is not the only thing in the way.** At this scale, 28× more depth reaching the expert changed
   nothing measurable about the action. If the gate were the sole bottleneck, it would have.
3. **What is still open** is whether the same holds for a policy that can do the task. Answering it needs a
   training budget within a factor of a few of the release's 320k samples, and the instrument to use is the
   paired comparison, not the ratio rule — the ratio rule needs a policy whose action depends on its image
   more than on its own sampler, which is a property this study measured and can now state as a precondition.

## Provenance

Frozen at `depthopen-freeze-1` before any arm readout existed. Amendments A1–A7, each recorded with its
reason before the affected cell ran, are in `JOURNAL.md`; the claims record is `CLAIMS.md`; every number
above is in `results/RESULTS.md` with the `metrics.json` it came from, and the rules that produced the
verdicts are `infra/pg/depthopen_rules.py`, gated on planted numbers in both directions before the arms ran.
