# When a neuron takes on a second task, does the task run through the first task's inputs?

*Draft, 2026-11-01, revised after a different-model read. Sources: the pre-registrations `SPEC.md` and `SPEC2.md`, their verdict files, and the banked activations. One figure. About 1,100 words against the 900 the second pre-registration asked for; the definitions and limits the read required take the difference.*

**Yes, in part.** At the step a neuron's second task appears, removing the first task's top inputs lowers the response to the second task by 0.226 [0.170, 0.308] of what removing its own inputs does. The null measured at the same step is 0.031 [0.021, 0.051]. The same-task ceiling is 0.65 [0.55, 0.74].

## What was measured

One neuron in OLMo 3, a 7-billion-parameter language model. A task is a cluster among the 50 passages where the neuron's output is largest. An older task is present at an early training checkpoint; a newer task first appears at a later checkpoint, known only to the gap between saved checkpoints. 150 pairs of an older and a newer task, on 104 neurons.

A task's drivers are the 50 earlier-layer neurons with the largest summed direct contribution to the neuron's output on the task's passages. The response is the neuron's output at one marked word per passage.

The test holds the older task's drivers at their average output and measures the drop in the response to the newer task's passages. It divides that by the drop when the newer task's own drivers are held. The quotient is the reuse ratio: 1 means equal dependence on both driver sets, 0 means none on the older set. Each ratio is a ratio of two means over 6 to 12 passages. Every interval is a 95% interval from resampling neurons, 2,000 draws.

The null is the sum of two different neurons, read as one neuron with two tasks; two neurons have no reason to share drivers. 56 sums. The ceiling is one task split into two document-disjoint halves, read as two tasks; 138 reads of 129 splits.

## At the step the newer task appears

The ratio is 0.226 [0.170, 0.308] over 148 pairs; 2 were set aside because their own drivers moved the response too little to read. The ceiling is 0.65 [0.55, 0.74].

The null depends on when it is measured. At the end of training the two-neuron sum gives 0.13 on the same footing, or 0.17 [0.12, 0.22] in the count-matched variant the first pre-registration used. That overlaps 0.226, so the first rule read no reuse. The second pre-registration was written after that reading and before the null existed at the early steps. Its rule: measure the null at the same steps as the pairs, and compare there if its 95th percentile is at least 0.20 below the ceiling. At the early steps the sum gives 0.031 [0.021, 0.051], the gap to the ceiling is 0.37, and the pair ratio is above the null with no overlap. Both readings are reported; the second is the like-for-like one.

Holding the older task's drivers lowers the response by 11%; the newer task's own drivers lower it by 53%. Three other sets of 50 earlier-layer neurons lower it by under 1% at these steps. The first set matches each driver by average output. The second is the drivers of another neuron of the same layer, sign and weight size. The third matches each driver by activity on the newer task's passages. The rules compare against the last two and read the drop as specific; older drivers minus the activity-matched set is 0.126 [0.100, 0.141]. At the end of training the three sets give 2% to 8%.

A clustering step labelled a pair related when the marked word plays the same kind of role in both tasks' passages: 57 related, 93 unrelated. Related pairs give 0.38, unrelated 0.155 [0.126, 0.210]; the difference is 0.227 [0.133, 0.297]. The 92 live unrelated pairs are inside the end-of-training null (0.17) and above the same-step null (0.03); this comparison alone is a reported item with no rule. A pre-stated test asked whether the related pairs are two groups, same-task and separate-task, and read "neither". Related pairs with high ratios share 0.34 [0.28, 0.38] of their drivers with the older task, against 0.41 [0.34, 0.46] for a same-task split and 0.10 for unrelated pairs. The rule's sentence for that outcome: related pairs reuse at half strength on the median, quartiles 0.22 and 0.59.

A second labeller, Sonnet 5.5 asked whether the two passage sets are about the same kind of thing, failed its own control. It called 20 of 30 same-task splits related, under the 0.85 bar, so its labels were not used. A follow-up question about the marked words' roles, run afterwards as a dated exploratory step, failed the same control at 19 of 30. The gap between related and unrelated pairs is a claim under the clustering labels only, and about a third of the clustering step's own tasks do not look like one kind of thing to a reader.

## Over training

By the end of training the ratio rises by a paired median of 0.098 [0.068, 0.128]; the ceiling rises by 0.081 [0.052, 0.119] over 138 reads. The difference, 0.017 [−0.031, 0.053], includes zero, and the rule reads the rise as generic: it occurs between any two passage sets of one neuron. The overlap between the two driver sets does not converge: pairs +0.020 [0.020, 0.040], splits +0.040 [−0.020, 0.160]. Why the rise happens was not measured.

## Predictions written before the data

| quantity | predicted | refuted if | observed | outcome |
|---|---|---|---|---|
| null at the early steps | 0.14 [0.09, 0.19] | outside [0.05, 0.25] | 0.031 [0.021, 0.051] | refuted |
| gap from the null's 95th percentile to the ceiling | 0.25 | under 0.20 | 0.366 | landed |
| reuse at the early steps, against that null | no (overlap) | not refuted | 0.226 [0.170, 0.308] vs 0.031 [0.021, 0.051], no overlap | refuted |
| drop from the activity-matched set | 0.02 | over 0.06 | −0.005 [−0.012, 0.001], n 148 | landed |
| older drivers minus activity-matched set | above zero | interval contains 0 | 0.126 [0.100, 0.141] | landed |
| rise of the ceiling over training | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 | 0.081 [0.052, 0.119] | landed |
| rise of the ratio beyond the ceiling's | none | interval above 0 | 0.017 [−0.031, 0.053] | landed |
| related pairs are two groups | yes | partial or neither | neither; shared drivers 0.34 [0.28, 0.38] vs 0.41 [0.34, 0.46] | refuted |
| driver overlap converges | yes, +0.04 | either interval contains 0 | pairs +0.020 [0.020, 0.040], splits +0.040 [−0.020, 0.160] | refuted |
| second labeller agrees with the clustering labels | ≥ 0.75 | under 0.65 | 0.653 | between |
| related-minus-unrelated gap under those labels | above zero | interval contains 0 | not read: the labeller failed its control | not read |

Five landed, four did not, one fell between, one was not read. Two of the four misses have one cause: the null at the early steps was expected near its end-of-training value.

## Limits

One model, one training run; every claim at the neuron's top-50 activation. The labels come from one clustering step, two reader questions did not reproduce them, and the gap's interval is 0.16 wide. The label is a property of the passage clusters, so the gap is correlational across pairs while each ratio is causal within a pair. Drivers are earlier-layer neurons chosen by direct contribution; attention is not measured, though holding a neuron fixed removes all of its paths. Holding a neuron at its average output is an intervention the model never saw; the identity check and the energy-matched set bound its side effects without removing them. The same-step null is read on full passage sets without count matching, with mixing weight and side labels fixed at the end of training. A mislabelled side can only raise it. 15 of the 65 splits that set the room rule are also primary ceilings; room is reported both ways. One small-response passage can move a pair's ratio.

## Where this sits

Eliwat's checkpoint study on Pythia-410m found that unrelated facets of a neuron share no drivers when they form. By driver overlap our unrelated pairs agree, sharing 0.10 of 50 drivers at the early step; by the ablation ratio they are above the same-step null. Read with the second pre-registration's verdicts, the first's decision rule names attention heads as drivers for the next study; the output side stays the alternative; the choice is the user's.

![Reuse ratio per pair at its early step](results/primary/figures/fig1_I_per_job.png)

*Each point is one pair's ratio at the step its newer task appeared, in three groups by the neuron's layer. The dotted line with its band is the same-step null (0.03); the solid grey line is the end-of-training null (0.17); the dashed line is the ceiling (0.65); the red point is the median over the 148 pairs with its interval. In the figure's own labels, I is the ratio, "planted" the two-neuron sum, "job" a task, "tercile" a layer group, R1 and R1b the first and second rule.*

Pre-registrations: `studies/reuse/SPEC.md`, `studies/reuse/SPEC2.md`. Verdicts: `results/primary/verdict.json`, `results/amend2/verdict2.json`, `results/amend2/judge/verdict_judge.json`, `results/primary/offline2.json`. Reviews: `results/REVIEW_2026-11-01.md`, `results/REVIEW_2026-11-01_second.md`, `results/REVIEW_amend2.md`. Bank: `s3://pg-lineage-769063704696/results/reuse/`.
