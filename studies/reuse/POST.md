# When a neuron takes on a second task, does the task run through the first task's inputs?

*Draft, 2026-11-01, after four different-model reads; the longer draft with every definition and limit spelled out is `POST_full.md`. Sources: the pre-registrations `SPEC.md`, `SPEC2.md`, `SPEC3_phase0.md`, `SPEC_B_heads.md` and `SPEC_A_output.md`, their verdict files, and the banked activations. One figure.*

**Yes under the rule fixed in the second pre-registration; no under the first's.** At the birth checkpoint the median reuse ratio over 148 live cases is 0.226 [0.170, 0.308]. A two-neuron null measured at the birth checkpoints gives 0.031 [0.021, 0.051]; at the final checkpoint, 0.174 [0.117, 0.221]. A same-task ceiling gives 0.65 [0.55, 0.74].

## What was measured

OLMo 3, 7 billion parameters, at checkpoints of its first training stage, the last being the final checkpoint. A task is a cluster among the 50 passages where a neuron's output, read with one sign, is largest. An older task is present at an earlier checkpoint; a newer task first appears later, at its birth checkpoint. A case is one older and one newer task of the same neuron and sign: 150 cases on 104 neurons.

A task's drivers are the 50 earlier-layer neurons with the largest summed direct contribution to the neuron's output on the task's passages. The response is that output at one marked token per passage.

The test holds the older task's drivers at their average output and measures the drop in the response to the newer task's passages. It divides that by the drop when the newer task's own drivers are held. That quotient is the reuse ratio: 1 means equal dependence on both sets, 0 none on the older. Cases whose own drivers barely move the response are set aside. Values are medians over the live cases. Intervals are 95% intervals from 2,000 bootstrap resamples.

The null is one neuron's output plus a weighted output of a second, unrelated neuron, read as one neuron with two tasks: 56 sums. The ceiling is one task split into two halves that share no document: 138 reads of 129 splits.

## At the birth checkpoint

At the final checkpoint the sum gives 0.174 [0.117, 0.221], which overlaps the cases' interval: the first rule read no reuse. The second pre-registration was written after that reading and before the null existed at the birth checkpoints. Its rule: measure the null there, and compare there if its 95th percentile is at least 0.20 below the ceiling. At the birth checkpoints the sum gives 0.031 [0.021, 0.051] and its 95th percentile, 0.288, is 0.37 below the ceiling. The cases' interval lies above the null's: not refuted.

Holding the older task's drivers lowers the response by a median 11%; the newer task's own drivers lower it by 53%. Three control sets of 50 earlier-layer neurons lower it by under 1%. They match the drivers by average output, take another neuron's drivers of the same layer, sign and weight size, or match by activity on the newer task's passages. The older drivers' drop exceeds the second control's by 0.084 [0.060, 0.122] and the third's by 0.126 [0.100, 0.141]; the rules call that specific.

The tasks and relatedness labels come from a clustering step run by Sonnet 5.5 on final-checkpoint passages, grouping "by what drives the neuron, not by topic alone". Related cases (56) give a median ratio of 0.38, unrelated (92) 0.155 [0.121, 0.209]; the difference is 0.227 [0.133, 0.297]. A pre-stated test of whether the related cases are two groups, same-task and separate-task, read "neither". The high group shares 0.34 [0.28, 0.38] of its drivers with the older task, a same-task split 0.41 [0.34, 0.46], the low group 0.14 [0.12, 0.18], unrelated cases 0.10. The rule's sentence: related cases reuse at half strength.

Three runs of a Sonnet 5.5 reader were tried. A topic question and a token-role question each failed their control, calling 20 and 19 of 30 same-task splits related against a 0.85 bar. A pre-registered third run first asked whether each passage set has one token role (coherent) or several (mixed). It passed its controls (27 of 30 one-token sets coherent, 30 of 30 two-neuron sets mixed) and called 109 of 129 older tasks not coherent. On the 20 coherent ones the token-role question called 13 of 20 pairs of halves related. No reader label set was used. The gap is a claim under the clustering labels only. The reader's labels do not match the clustering step's groups, and it matched its own earlier labels on 7 of those 12.

## Over training

From birth to the final checkpoint the ratio rises by a paired median of 0.098 [0.068, 0.128] over 147 cases; the ceiling rises by 0.081 [0.052, 0.119] over 138 reads. The difference, 0.017 [−0.031, 0.053], includes zero: no difference from the rise between two halves of one task was detected. The two sets' common share of drivers does not converge (rule: "no change").

## Predictions written before the new data

| quantity | predicted | refuted if | observed | outcome |
|---|---|---|---|---|
| null at the birth checkpoints | 0.14 [0.09, 0.19] | outside [0.05, 0.25] | 0.031 [0.021, 0.051] | refuted |
| gap from the null's 95th percentile to the ceiling | 0.25 | under 0.20 | 0.366 | landed |
| reuse at the birth checkpoints | no (intervals overlap) | no overlap, cases higher | no overlap, cases higher | refuted |
| drop from the activity-matched control | 0.02 | over 0.06 | −0.005 [−0.012, 0.001] | landed |
| older drivers minus activity-matched control | above zero | interval contains 0 | 0.126 [0.100, 0.141] | landed |
| rise of the ceiling | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 | 0.081 [0.052, 0.119] | landed |
| rise of the ratio beyond the ceiling's | none | interval above 0 | 0.017 [−0.031, 0.053] | landed |
| related cases are two groups (rule pre-stated after the bank was seen) | yes | partial or neither | neither | refuted |
| driver sets converge (rule pre-stated after the bank was seen) | yes, +0.04 | either interval contains 0 | +0.020 cases, +0.040 [−0.020, 0.160] splits | refuted |
| second labeller agrees with the clustering labels | ≥ 0.75 | under 0.65 | 0.653, labeller failed its control | between |
| gap under those labels | above zero | interval contains 0 | not read | not read |

## Limits

One model, one run; every claim at the neuron's top-50 activation. The labels come from one clustering step; no reader relatedness label passed its control. The gap is correlational across cases, with a 0.16-wide interval. A later test with attention heads as drivers could not be read (Results 21–22). Holding a neuron at its average output is an input pattern absent from training; identity and matched controls bound its side effects. The birth-checkpoint null is read on full passage sets, without count matching or the cases' set-aside rule.

## Where this sits

Muhammed Eliwat's recgen-checkpoints study on Pythia-410m (github.com/Meliwat/recgen-checkpoints) is credited as the first input-side test. Two later pre-registered tests each failed a pre-registered check before a rule could be read. One used attention heads as the drivers; the other read the neurons downstream of the pole. `results/RESULTS.md` Results 21–23 give the numbers. The next study's choice is open.

![Reuse ratio per case at its birth checkpoint](results/primary/figures/fig1_I_per_job.png)

*Each dot is one live case at its birth checkpoint, in three layer groups; one live case (−2.39) and one set-aside case (−0.57) lie below the axis, and × marks the other set-aside case. Grey boxes and ticks: the final-checkpoint null's 5th to 95th percentile and median per group; hatched boxes: the birth-checkpoint null's 5th to 95th percentile. Solid grey line with band: final-checkpoint null median 0.17 with its interval. Dotted line with band, and the open square: birth-checkpoint null median 0.03 with its interval. Dashed line with band: ceiling 0.65. Red point: median over the 148 live cases with its interval. In the figure's labels, I is the ratio, "planted" the two-neuron sum, "job" a task, "birth" the birth checkpoint, T_15 the final checkpoint, "tercile" a layer group, R1 and R1b the first and second rule.*

Pre-registrations: `studies/reuse/SPEC.md`, `studies/reuse/SPEC2.md`, `studies/reuse/SPEC3_phase0.md`, `studies/reuse/SPEC_B_heads.md`, `studies/reuse/SPEC_A_output.md`. Verdicts: `results/primary/verdict.json`, `results/amend2/verdict2.json`, `results/amend2/judge/verdict_judge.json`, `results/amend2/judge_v2/verdict_judge.json` (exploratory), `results/phase0/verdict_coherence.json`, `results/phase0/verdict_relatedness.json`, `results/primary/offline2.json`. Reviews: `results/REVIEW_2026-11-01.md`, `results/REVIEW_2026-11-01_second.md`, `results/REVIEW_amend2.md`, `results/REVIEW_phase0.md`.
