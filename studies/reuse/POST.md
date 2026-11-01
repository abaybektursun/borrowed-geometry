# When a neuron takes on a second task, does the task run through the first task's inputs?

*Draft, 2026-11-01, revised after two different-model reads. Sources: the pre-registrations `SPEC.md` and `SPEC2.md`, their verdict files, and the banked activations. One figure. About 1,390 words of body text, 1,790 with the table and caption, against the 900 the second pre-registration asked for; the definitions and limits the reads required take the difference.*

**Yes, in part. At the checkpoint where a neuron's newer task first appears, the median reuse ratio is 0.226 [0.170, 0.308]. A two-neuron null measured at the same checkpoints gives 0.031 [0.021, 0.051]; a same-task ceiling gives 0.65 [0.55, 0.74].** The ratio is defined below.

## What was measured

The model is OLMo 3, 7 billion parameters, read at checkpoints saved during its first training stage. The last of them, step 1,413,814, is called the final checkpoint here. A case is one neuron read with one sign of its output. A task is a cluster among the 50 passages where that output is largest. An older task is present at an early checkpoint. A newer task first appears at a later checkpoint, known only to within the spacing of the saved checkpoints. There are 150 cases, each an older and a newer task of the same neuron, on 104 neurons.

A task's drivers are the 50 earlier-layer neurons with the largest summed direct contribution to the neuron's output on the task's passages. The response is the neuron's output at one marked token per passage.

The test holds the older task's drivers at their average output and measures the drop in the response to the newer task's passages. It divides that by the drop when the newer task's own drivers are held. The quotient is the reuse ratio: 1 means equal dependence on both driver sets, 0 means none on the older set. Each ratio is a ratio of two means over 6 to 12 passages. Reported values are medians over cases. Intervals are 95% intervals from 2,000 resamples. The resampled unit is the neuron for the cases, the pair within a layer group for the null, and the split for the same-task shared-driver share.

The null is the sum of two neurons chosen without regard to each other, read as one neuron with two tasks. It measures how much dependence the test reports when none was built in. There are 56 such sums. The ceiling is one task split into two halves that share no document, read as two tasks: 138 reads of 129 splits.

## At the checkpoint where the newer task appears

The median ratio is 0.226 [0.170, 0.308] over 148 cases. Two of the 150 were set aside because their own drivers moved the response too little to read. The ceiling is 0.65 [0.55, 0.74].

The null depends on the checkpoint. At the final checkpoint the two-neuron sum gives 0.177 under the same aggregation. With the passage counts matched to the cases it gives 0.174 [0.117, 0.221], the value the first pre-registration used. That interval overlaps the cases' interval, so the first rule read no reuse. The second pre-registration was written after that reading and before the null existed at the early checkpoints. Its rule: measure the null at the same checkpoints as the cases, and compare there if its 95th percentile is at least 0.20 below the ceiling. At the early checkpoints the sum gives 0.031 [0.021, 0.051] and the gap to the ceiling is 0.37. The cases' interval lies above the null's with no overlap. Both readings are reported; the second is the like-for-like one.

Holding the older task's drivers lowers the response by a median 11%; the newer task's own drivers lower it by 53%. Three other sets of 50 earlier-layer neurons lower it by under 1% at these checkpoints. The first matches each driver by average output. The second is the drivers of another neuron of the same layer, sign and weight size. The third matches each driver by activity on the newer task's passages. The rules compare the older drivers against the second set, 0.084 [0.060, 0.122], and the third, 0.126 [0.100, 0.141]. They read the drop as specific to those two controls. At the final checkpoint the three sets lower the response by 2% to 8%.

The clustering step that defined the tasks is also Sonnet 5.5. It groups a neuron's passages by what drives the neuron rather than by topic, and marks a newer cluster related when it reads as an offshoot of the older one. Its two samples agree on 70% of tasks, and the labels were assigned on final-checkpoint passages. 57 cases are related and 93 unrelated; 56 and 92 are live. Related cases give a median ratio of 0.38, unrelated 0.155 [0.126, 0.210]; the difference is 0.227 [0.133, 0.297]. The unrelated cases alone sit inside the final-checkpoint null's interval and above the same-checkpoint null's. That comparison is a reported item with no rule.

A pre-stated test split the related cases at 0.414, the midpoint of null and ceiling, into 25 high and 31 low. It asked whether they are two groups, same-task and separate-task. The high group shares 0.34 [0.28, 0.38] of its drivers with the older task; a same-task split shares 0.41 [0.34, 0.46]. The low group shares 0.14 [0.12, 0.18]; unrelated cases share 0.10. The rule read "neither". Its sentence for that outcome: related cases reuse at half strength on the median, 0.56 of the way from null to ceiling, with quartiles 0.22 and 0.59.

A second labeller, Sonnet 5.5 asked whether the two passage sets are about the same kind of thing, failed its control. It called 20 of 30 same-task splits related, under the 0.85 bar, so its labels were not used. A second question about the marked tokens' roles was run on 2026-11-01 at 17:12 CST as a dated exploratory step. It failed the same control at 19 of 30 and was not used either. No independent label source passed its control, so the related-versus-unrelated gap is a claim under the clustering labels only.

## Over training

From the early checkpoint to the final one the ratio rises by a paired median of 0.098 [0.068, 0.128] over 147 cases. The ceiling rises by 0.081 [0.052, 0.119] over 138 reads. The difference, 0.017 [−0.031, 0.053], includes zero. The rule reads the rise as generic: the same rise occurs between the two halves of one task. A pre-stated test asked whether the two driver sets converge, that is whether their shared share grows. Cases: +0.020 [0.020, 0.040] over 147. Same-task splits: +0.040 [−0.020, 0.160] over 17 reads of 15 splits. The rule read "no change" because the splits' interval includes zero. Why the rise happens was not measured.

## Predictions written before the data

| quantity | predicted | refuted if | observed | outcome |
|---|---|---|---|---|
| null at the early checkpoints | 0.14 [0.09, 0.19] | outside [0.05, 0.25] | 0.031 [0.021, 0.051] | refuted |
| gap from the null's 95th percentile to the ceiling | 0.25 | under 0.20 | 0.366 | landed |
| reuse at the early checkpoints, against that null | no (intervals overlap) | no overlap, cases higher | 0.226 [0.170, 0.308] vs 0.031 [0.021, 0.051], no overlap | refuted |
| drop from the activity-matched set | 0.02 | over 0.06 | −0.005 [−0.012, 0.001], n 148 | landed |
| older drivers minus activity-matched set | above zero | interval contains 0 | 0.126 [0.100, 0.141] | landed |
| rise of the ceiling over training | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 | 0.081 [0.052, 0.119] | landed |
| rise of the ratio beyond the ceiling's | none | interval above 0 | 0.017 [−0.031, 0.053] | landed |
| related cases are two groups | yes | partial or neither | neither; high group's shared share 0.34 [0.28, 0.38] vs 0.41 [0.34, 0.46] | refuted |
| driver sets converge | yes, +0.04 | either interval contains 0 | cases +0.020 [0.020, 0.040], splits +0.040 [−0.020, 0.160] | refuted |
| second labeller agrees with the clustering labels | ≥ 0.75 | under 0.65 | 0.653, from a labeller that failed its control | between |
| related-minus-unrelated gap under those labels | above zero | interval contains 0 | not read: the labeller failed its control | not read |

Five landed, four did not, one fell between, one was not read. Two of the four misses have one cause: the null at the early checkpoints was expected near its final-checkpoint value.

## Limits

One model, one training run. Every claim is at the neuron's top-50 activation. The relatedness label comes from one clustering step whose two samples agree on 70% of tasks. No independent labeller passed its control, and the gap's interval is 0.16 wide. The label is a property of the passage clusters, so the gap is correlational across cases while each ratio is causal within a case. Drivers are earlier-layer neurons chosen by direct contribution. Attention is not measured, though holding a neuron fixed removes all of its paths. Holding a neuron at its average output is an input pattern absent from training. A check that holding nothing changes nothing, and the output-matched control set, bound its side effects without removing them. The same-checkpoint null is read on full passage sets, without count matching and without the cases' set-aside rule. That rule would have set aside 13, 8, 8 and 5 of the 56 sums at the four earliest checkpoints. The two neurons' mixing weight and side assignment are fixed at the final checkpoint. A full shuffle of the side assignment gives 0.667; partial errors were not measured. The first rule's room check at the final checkpoint, 0.329, reused 15 splits that are also case ceilings; without them it is 0.313. One small-response passage can move a case's ratio.

## Where this sits

Eliwat's checkpoint study on Pythia-410m found that unrelated facets of a neuron share no drivers when they form. Our unrelated cases share 5 of 50 drivers (0.10) at the early checkpoint. The two-neuron null, measured at the final checkpoint only, shares 0.5 of 50 (0.01). By the ablation ratio the unrelated cases sit above the same-checkpoint null. The two studies agree in direction and differ in degree. Read with the second pre-registration's verdicts, the first's decision rule names attention heads as drivers for the next study. The output side stays the alternative; the choice of the next study is open.

![Reuse ratio per case at its early checkpoint](results/primary/figures/fig1_I_per_job.png)

*Each dot is one live case's ratio at the checkpoint where its newer task appeared, in three groups by the neuron's layer. The × is a set-aside case, and 2 live dots lie outside the axis. Grey boxes and ticks: the final-checkpoint null's 5th to 95th percentile and median per layer group. Hatched boxes: the same for the same-checkpoint null. Solid grey line: final-checkpoint null median, 0.17. Dotted line with its band, and the open square: same-checkpoint null median, 0.03, with its interval. Dashed line: ceiling, 0.65. Red point: median over the 148 live cases with its interval. In the figure's own labels, I is the ratio, "planted" the two-neuron sum, "job" a task, "tercile" a layer group, R1 and R1b the first and second rule.*

Pre-registrations: `studies/reuse/SPEC.md`, `studies/reuse/SPEC2.md`. Verdicts: `results/primary/verdict.json`, `results/amend2/verdict2.json`, `results/amend2/judge/verdict_judge.json`, `results/amend2/judge_v2/verdict_judge.json` (exploratory), `results/primary/offline2.json`. Reviews: `results/REVIEW_2026-11-01.md`, `results/REVIEW_2026-11-01_second.md`, `results/REVIEW_amend2.md`. Bank: `s3://pg-lineage-769063704696/results/reuse/`.
