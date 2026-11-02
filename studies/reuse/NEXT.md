# After REUSE: the three next steps, in order

User's decision, 2026-11-01 18:25 CST, asked which of the three open directions the next spec should take: "why not all of them?" This page fixes the order and the budget; each step gets its own pre-registration, frozen before any compute, and its own go from the user before any launch.

## 0. Phase 0: validate the clusterer's tasks (0 GPU, about $2 API, one offline run)

Why first: both judge instruments failed the same-task control (20 and 19 of 30 same-job splits called related), and the second failure shows the control itself is in question: UNITE's clusterer jobs are not always coherent enough for two document-disjoint halves to read as one kind of thing. Every relatedness label, and R4, rests on those jobs.

What: an independent reader (Sonnet 5.5 through the direct path, one Message Batch) scores within-job coherence for every primary job's own ceiling split and for the 56 planted sides, blind, with the gate set on the planted sides (coherent by construction: one neuron's own job) and the two-neuron sides (incoherent by construction). Output: a coherence score per job. Then, offline and with no new forward, R4 is recomputed on the jobs whose coherence passes, and the relatedness judge is rerun only on those, with the same-job splits of coherent jobs as the control. If the gate still fails there, relatedness labels are dropped from the program.

## 1. Spec B: attention heads as drivers (about 1.5 GPU-h, $0 API)

SPEC §1's "yes and specific" branch, read with R1b. Same 150 cases, same checkpoints. Drivers become the top attention heads by direct attribution to the pole at the marked token; the ablation holds a head's output at its background mean. The same four arms (own, cross, random-matched, foreign) plus the activity-matched control, the same-job ceiling and the two-neuron null, all read at the birth checkpoints from the start. Question: does the new job run through the old job's heads, and is that reuse larger or smaller than through MLP drivers (0.226)?

## 2. Spec A: the output side (about 1 GPU-h, $0 API)

SPEC §1's branch under the frozen R1. Question: when a pole takes on a new job, does the new job write to the same downstream readers as the old one? Measurement: the pole's direct effect on its top downstream MLP neurons and on the logits, per job, at birth and at T_15; the overlap of the two jobs' top-50 readers against the same-job split (ceiling) and the two-neuron sum (null), both at the birth checkpoints; an ablation readout (hold the pole, read the downstream neuron) so the number is causal, as in REUSE.

## Lessons carried into every spec

References at the same checkpoint as the cases (the T_15 reference cost REUSE its first headline). The cancel rule applied to references and cases alike. Driver sets re-ranked per checkpoint and never assumed stable. Point predictions with refuting observations written before the data; the labels' instrument validated before the labels are used. Budget for all three: about 2.5 GPU-h of the 3.3 left on the study's 5.0, and under $5 of API across both keys. Specs B and A can share one pipeline on the same nine loads if both are frozen before the launch.
