# NEURONSHOW — probe notebook

Manual mechanistic exploration, no statistics, no judge (owner, 2026-10-27). Every probe: the question, the prediction
written before the probe as an if-then, the exact request, the raw output (long samples trimmed to about 60 words,
trims marked […]), and the update. Server: `infra/pg/probe_server.py` (operations in `infra/pg/PROBES.md`); doses in
residual-RMS units of the pole's layer; temperature 0.7 (NEURONRW); n ≤ 5; 60–80 new tokens. Position convention of the
server: absolute token indices of BOS + prompt + generated tokens; "last" = P − 1, the position whose output is the
first generated token; the first generated token itself sits at index P.

Session 1 (2026-10-27): station on vast.ai (runbook `infra/vast/operations/2026-10-26_neuronshow_path.md`); raw files in
`studies/neuronshow/probes/2026-10-27_s1/`.

## Q1. Is "laboratory" a token or a topic? O7 L30N6507- (the medicine neuron)

**What I now think this neuron is:** (before session 1) a late-layer (30 of 32) pole whose output direction is close to
the unembedding of " laboratory" (rank 1 of its banked attested top 20: laboratory, laboratories, spa, baths, Laboratory,
Spa, phys, Clinic, assays, clinic …); its input label (health/medicine words come next) is adjacent, not the same thing.
At dose 16 on neutral prompts NEURONRW saw "laboratory" in 48 of 50 samples.

### Q1.0 Unsteered baseline (dose 0 through the push hook)

Question: what does O7 write after "The following was written yesterday.\n\n" with nothing pushed?
Prediction: if the dose-0 path is the identity (startup check), these are ordinary diary or news openings with no
medical or laboratory words.

### Q1.1 Push at every token (positions "gen", dose 16)

Question: does the NEURONRW lab scene reproduce on this prompt?
Prediction: if the neuron's write is " laboratory", most of the 5 samples contain "laboratory" (NEURONRW: 48 of 50 on
neutral prompts at 16), often more than once, while the rest of the sentence stays grammatical.

### Q1.2 Push at P − 1 only (positions "last", dose 16)

Question: token or topic?
Prediction: if the neuron writes a token, the first generated word becomes "laboratory" (or Lab/Laboratories) in most
samples and the continuation then runs on ordinary text, with "laboratory" rarely repeated; if it writes a topic that
needs to be held, the first word may change but no lab scene follows.

