# When a neuron takes on a second task, does the task run through the first task's inputs?

*Draft, 2026-11-02, after four different-model reads; the longer draft with every definition and limit spelled out is `POST_full.md`. Sources: the pre-registrations `SPEC.md`, `SPEC2.md`, `SPEC3_phase0.md`, `SPEC_B_heads.md`, `SPEC_A_output.md` and `SPEC4_birth.md`, their verdict files, and the banked activations. One figure.*

**Yes under the rule fixed in the second pre-registration; no under the first's.** At the birth checkpoint the median reuse ratio over 148 live cases is 0.226 [0.170, 0.308]. A two-neuron null measured at the birth checkpoints gives 0.031 [0.021, 0.051]; at the final checkpoint, 0.174 [0.117, 0.221]. A same-task ceiling gives 0.65 [0.55, 0.74].

## What was measured

OLMo 3 (7B) at checkpoints of its first training stage, the last being the final one. A task is a cluster among the 50 passages where a neuron's output, read with one sign, is largest. An older task is present at an earlier checkpoint; a newer task first appears later, at its birth checkpoint. A case is one older and one newer task of the same neuron and sign: 150 cases on 104 neurons. A neuron read with one sign is called a pole below.

A task's drivers are the 50 earlier-layer neurons with the largest summed direct contribution to the neuron's output on the task's passages. The response is that output at one marked token per passage.

The test holds the older task's drivers at their average output and measures the drop in the response to the newer task's passages. That drop, divided by the drop when the newer task's own drivers are held, is the reuse ratio. It is 1 for equal dependence on both sets, 0 for none on the older. Cases whose own drivers barely move the response are set aside. Medians over the live cases (those not set aside), with 95% intervals from 2,000 resamples over neurons.

The null is one neuron's output plus a weighted output of a second, unrelated neuron, read as one neuron with two tasks: 56 sums. The ceiling is one task split into two halves that share no document: 138 reads of 129 splits.

## At the birth checkpoint

At the final checkpoint the sum gives 0.174 [0.117, 0.221], overlapping the cases' interval: the first rule read no reuse. The second pre-registration, written before the null existed at the birth checkpoints, compares there if the null's 95th percentile is at least 0.20 below the ceiling. At the birth checkpoints the sum gives 0.031 [0.021, 0.051], 95th percentile 0.288, 0.37 below the ceiling. The cases' interval lies above the null's: not refuted.

Holding the older task's drivers lowers the response by a median 11%; the newer task's own drivers lower it by 53%. Three control sets of 50 earlier-layer neurons lower it by under 1%: neurons matched by average output, another neuron's drivers, and neurons matched by activity on the newer task's passages. The older drivers' drop exceeds the second control's by 0.084 [0.060, 0.122] and the third's by 0.126 [0.100, 0.141]; the rules call that specific.

The relatedness labels come from a Sonnet 5.5 clustering step. Related cases (56) give a median ratio of 0.38, unrelated (92) 0.155 [0.121, 0.209]; the difference is 0.227 [0.133, 0.297]. A pre-stated test of whether the related cases form two groups read "neither". The high group shares 0.34 [0.28, 0.38] of its drivers with the older task, a same-task split 0.41 [0.34, 0.46], the low group 0.14 [0.12, 0.18], unrelated cases 0.10. The rule's sentence: related cases reuse at half strength.

Three Sonnet 5.5 reader runs were tried; two failed their control and the third called 109 of 129 older tasks mixed. No reader label set was used; the gap is a claim under the clustering labels only.

Without labels (and with the next section's high-background neurons set aside), a neuron's two tasks share 0.12 [0.08, 0.16] of their 50 drivers on 91 fresh cases. Two unrelated neurons give 0.06 at the 95th percentile, two halves of one task 0.38. Pre-registered; it held.

## Over training

From birth to the final checkpoint the ratio rises by a paired median of 0.098 [0.068, 0.128] over 147 cases; the ceiling by 0.081 [0.052, 0.119] over 138 reads. The difference, 0.017 [−0.031, 0.053], includes zero: no difference from the rise between two halves of one task was detected. The two sets' common share of drivers does not converge (rule: "no change"). An exploratory look suggested that the 1% of earlier-layer neurons with the largest average output raise every control holding them. A later pre-registration re-read the 150 cases with them excluded from every set. The final-checkpoint null falls from 0.163 to 0.065, with 0.053 [0.025, 0.085] of its rise since birth left. The cases' ratio there is 0.294 [0.229, 0.345], above it as 0.375 was above 0.163; at birth 0.207 against 0.012. The rise over training still equals the halves'.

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

One model, one run; every claim at the neuron's top-50 activation. The labels come from one clustering step; no reader relatedness label passed its control. The gap is correlational across cases, with a 0.16-wide interval. Holding a neuron at its average output is an input pattern absent from training; identity and matched controls bound the side effects. The birth-checkpoint null is read on full passage sets without the cases' set-aside rule.

## Where this sits

Muhammed Eliwat's recgen-checkpoints study on Pythia-410m (github.com/Meliwat/recgen-checkpoints) is the first test of this kind on a neuron's inputs. This study's two later tests, attention heads as drivers and the neurons downstream of the pole, each failed a pre-registered check before a rule could be read. Its fourth asked what is in place one checkpoint before a birth. Its gate failed: the neuron's output on the new task is already 0.95 of its birth value one checkpoint earlier. `results/RESULTS.md` Results 21–31 give the numbers.

![Reuse ratio per case at its birth checkpoint](results/primary/figures/fig1_I_per_job.png)

*Each dot is one live case at its birth checkpoint, in three layer groups; one live case (−2.39) and one set-aside case (−0.57) lie below the axis, and × marks the other set-aside case. Grey boxes and ticks: the final-checkpoint null's 5th to 95th percentile and median per group; hatched boxes: the birth-checkpoint null's 5th to 95th percentile. Solid grey line with band: final-checkpoint null median 0.17 with its interval. Dotted line with band, and the open square: birth-checkpoint null median 0.03 with its interval. Dashed line with band: ceiling 0.65. Red point: median over the 148 live cases with its interval. In the figure's labels, I is the ratio, "planted" the two-neuron sum, "job" a task, "birth" the birth checkpoint, T_15 the final checkpoint, "tercile" a layer group, R1 and R1b the first and second rule.*

Pre-registrations: `studies/reuse/SPEC.md`, `studies/reuse/SPEC2.md`, `studies/reuse/SPEC3_phase0.md`, `studies/reuse/SPEC_B_heads.md`, `studies/reuse/SPEC_A_output.md`, `studies/reuse/SPEC4_birth.md`. Verdicts: `results/birth/verdict_birth.json`, `results/primary/verdict.json`, `results/amend2/verdict2.json`, `results/amend2/judge/verdict_judge.json`, `results/amend2/judge_v2/verdict_judge.json` (exploratory), `results/phase0/verdict_coherence.json`, `results/phase0/verdict_relatedness.json`, `results/primary/offline2.json`. Reviews: `results/REVIEW_2026-11-01.md`, `results/REVIEW_2026-11-01_second.md`, `results/REVIEW_amend2.md`, `results/REVIEW_phase0.md`, `results/REVIEW_birth.md`.
