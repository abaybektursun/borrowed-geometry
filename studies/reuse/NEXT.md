# After REUSE: the three next steps, in order

User's decision, 2026-11-01 18:25 CST, asked which of the three open directions the next spec should take: "why not all of them?" This page fixes the order and the budget; each step gets its own pre-registration, frozen before any compute, and its own go from the user before any launch.

## 0. Phase 0: validate the clusterer's tasks — done 2026-11-01 ($1.29, 0 GPU; `SPEC3_phase0.md`, `results/REVIEW_phase0.md`, Results 19–20)

Outcome: a Sonnet 5.5 reader passes constructed controls and finds 109 of 129 clusterer jobs not coherent (78 with both halves mixed); on the 20 coherent jobs the relatedness question fails its control (13 of 20) and agrees with itself on only 7 of the same 12 pairs. SPEC3 §1 row 2. Consequence for steps 1 and 2 (coordinator's decision): no reader relatedness labels are bought; the clusterer's label is kept as a descriptive split and named as the clusterer's; a label-free split, where one is wanted, is the banked shared-driver share s, pre-stated.

## 1. Spec B: attention heads as drivers — **run 2026-11-01, cannot separate** (0.948 GPU-h with the sniper; `SPEC_B_heads.md`, `results/REVIEW_heads.md`, Results 21–22). The two-neuron null has no room at the head level (95th percentile 1.175 against a ceiling of 0.872); the readable items (own 0.41, cross beats foreign and activity-matched, I_head 0.69, heads shared 0.50 between a neuron's two jobs) are reported without a rule. Next, if pursued: a null from a real pole of a different neuron read on J's contexts, and position-restricted head ablation.

SPEC §1's "yes and specific" branch, read with R1b. Same 150 cases, same checkpoints. Drivers become the top attention heads by direct attribution to the pole at the marked token; the ablation holds a head's output at its background mean. The same four arms (own, cross, random-matched, foreign) plus the activity-matched control, the same-job ceiling and the two-neuron null, all read at the birth checkpoints from the start. Question: does the new job run through the old job's heads, and is that reuse larger or smaller than through MLP drivers (0.226)?

## 2. Spec A: the output side — **stopped at the sniper 2026-11-01** (`SPEC_A_output.md`, `results/REVIEW_heads.md` F3, Result 23). The positive control failed at every r: the first-order readers carry 0.2 to 1 percent of the pole's total downstream change and move barely more than random neurons. Next, if pursued: readers defined by realised effect on a held-out half of the contexts, a gate on own against random effect, and logit readers under a rule.

SPEC §1's branch under the frozen R1. Question: when a pole takes on a new job, does the new job write to the same downstream readers as the old one? Measurement: the pole's direct effect on its top downstream MLP neurons and on the logits, per job, at birth and at T_15; the overlap of the two jobs' top-50 readers against the same-job split (ceiling) and the two-neuron sum (null), both at the birth checkpoints; an ablation readout (hold the pole, read the downstream neuron) so the number is causal, as in REUSE.

## Lessons carried into every spec

References at the same checkpoint as the cases (the T_15 reference cost REUSE its first headline). The cancel rule applied to references and cases alike. Driver sets re-ranked per checkpoint and never assumed stable. Point predictions with refuting observations written before the data; the labels' instrument validated before the labels are used. Budget for all three: about 2.5 GPU-h of the 3.3 left on the study's 5.0, and under $5 of API across both keys. Specs B and A can share one pipeline on the same nine loads if both are frozen before the launch.
