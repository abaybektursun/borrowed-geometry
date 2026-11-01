# When a neuron learns a second task, does it build on the first one's inputs?

*Draft, 2026-11-01. Everything here comes from two pre-registered documents, `SPEC.md` and `SPEC2.md`, their verdict files, and the banked activations. The single figure is `results/primary/figures/fig1_I_per_job.png`.*

## What we measured

Take one neuron in a 7-billion-parameter language model (OLMo 3) and look at the text it fires on. Early in training it fires on one kind of text; we call that its old task. Later it also starts firing on a second kind of text, its new task. Because checkpoints were saved during training, we know the step at which the new task appeared.

A neuron is pushed by neurons in earlier layers. For each task we found the 50 earlier neurons that push this neuron hardest on that task's text, and we call them the task's drivers. The question: when the neuron took on the new task, did it build it on the old task's drivers, or on separate wiring?

The test is an ablation. Hold the old task's 50 drivers at their average output and measure how far the neuron's response to the new-task text drops. Compare with the drop when the new task's own 50 drivers are held. The ratio is the number we report. A ratio near 1 means the new task leans on the old task's drivers as much as on its own; near 0 means not at all.

Two reference points give the ratio a scale. For the low reference we built a fake neuron by adding two real neurons together, so its two tasks share no wiring by construction. For the high reference we split one task's text into two halves that share no documents and treated the halves as two tasks. We did this for 150 neuron-task pairs, at the step the new task appeared and at the end of training.

## What we found at the step the new task appeared

The ratio over the 150 pairs is 0.23. The high reference is 0.65.

The low reference depends on when it is measured, and that changed the headline. Measured at the end of training, the fake neuron gives 0.17, and the first write-up read 0.23 as "no reuse" because the two overlapped. Measured at the same steps as the pairs, which the second pre-registration fixed as the rule before the data existed, the fake neuron gives 0.03, with a gap of 0.37 between its upper tail and the high reference. Against that reference, 0.23 is clearly above the null. So the answer is yes: a new task runs in part through the old task's drivers, about a third of the way from "separate" to "same".

Three controls say the effect is specific to those drivers. Holding 50 random earlier neurons of matched strength changes the response by under 1 percent; so does holding the drivers of a different busy neuron in the same layer; so does holding 50 neurons chosen to be as active as the old drivers on the new text. Holding the old task's drivers cuts the response by 11 percent; the new task's own drivers cut it by 53 percent.

Pairs whose two kinds of text are about related things reuse more. By the labels from an earlier clustering step, 57 pairs are related and 93 are not. Related pairs score 0.38, over half of the way to the high reference. Unrelated pairs score 0.155, a fifth of the way, still above the null of 0.03. The related pairs are one spread-out group, not a mix of "same task" and "separate task": the ones with high ratios share a third of their drivers with the old task, while a same-task split shares 0.41 and unrelated pairs share 0.10.

## What happens over training

By the end of training the ratio has risen from 0.23 to 0.375. The high reference rises by about as much, from 0.65 to 0.72, and the difference between the two rises is 0.02 with an interval that includes zero. So the rise is not the new task migrating onto the old drivers. Which neurons are the drivers also does not change over training: the overlap between the two driver sets grows by 0.02. What grows is how much one set of drivers does for the other set of text, for any two sets of the same neuron. We measured the rise; we did not measure why it happens.

## The predictions we wrote down first

| quantity | predicted | observed | outcome |
|---|---|---|---|
| fake-neuron reference at the birth steps | 0.14 [0.09, 0.19] | 0.031 [0.021, 0.051] | refuted |
| gap between that reference's tail and the high reference | 0.25 | 0.366 | landed |
| reuse at birth, against that reference | no reuse | reuse, no overlap | refuted |
| drop from activity-matched neurons | 0.02 | −0.005 | landed |
| old drivers beat activity-matched neurons | yes | 0.126 [0.100, 0.141] | landed |
| rise of the high reference over training | 0.10 [0.05, 0.16] | 0.081 [0.052, 0.119] | landed |
| rise of the ratio beyond that | none | 0.017 [−0.031, 0.053] | landed |
| related pairs are two populations | yes | neither reading holds | refuted |
| driver sets converge over training | yes, +0.04 | no change | refuted |
| a second labeller agrees with the clustering labels | ≥ 0.75 | 0.653 | between |
| the related-versus-unrelated gap under those labels | holds | not read | not read |

Five landed, four did not, one fell between, one was not read. The two biggest misses point the same way: we expected the fake-neuron null at birth to look like the end-of-training one, and we expected the related pairs to split into two clean groups.

## Limits

This is one model and one training run. The labels "related" and "unrelated" come from a clustering step that groups text by what the marked word is doing, and a second labeller that compared topics did not reproduce them, so the related-versus-unrelated gap is a claim under those labels only. Drivers are neurons in earlier layers chosen by their direct effect; attention is not measured, though the ablation removes every path of the chosen neurons. Holding a neuron at its average output is an intervention the model never saw in training. The fake-neuron reference at the birth steps uses the mixing weight and side labels fixed at the end of training, which can only raise it, not lower it. The ratio for a pair is a mean over a dozen contexts and one small-activation context can swing it.

## Where this sits

Muhammed Eliwat's checkpoint study on Pythia-410m found that unrelated facets of a neuron share no drivers when they form. Our unrelated pairs agree with that under the end-of-training reference and disagree under the same-step reference, where they sit a fifth of the way to the same-task ceiling. Related pairs sit over half way. Under the first pre-registration's decision rule, "yes and specific" sends the next study to attention heads as drivers.

Pre-registrations: `studies/reuse/SPEC.md`, `studies/reuse/SPEC2.md`. Verdicts: `results/primary/verdict.json`, `results/amend2/verdict2.json`, `results/amend2/judge/verdict_judge.json`, `results/primary/offline2.json`. Reviews: `results/REVIEW_2026-11-01.md`, `results/REVIEW_2026-11-01_second.md`, `results/REVIEW_amend2.md`. Bank: `s3://pg-lineage-769063704696/results/reuse/`.
