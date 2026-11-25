# Two screenshot personas, 2026-10-27

User asks to run https://x.com/nautamine/status/2115116538533392836 and answer
“but what happens if you combine these two?” Source images and public atlas
identify Qwen3-8B L8 N9994 positive, alpha 1.0 (topology student) and L16 N1887
negative, alpha .75 (adult-film performer). The latter source output loops.
The source's revision, dtype, batch, exact hook rounding and repetition stopper
are not published on the page; our replication must disclose these differences.

Before compute: searched exact site and neuron identifiers in the current
research and job directories; no prior measurement of this pair found.
Related local measurements: SESSION2.md Q3 (unsupported composition of other
neurons), Q4 and probes/2026-10-27_s2/q4_06–08 (a different Qwen3.5 pair).
These cannot establish anything about the present Qwen3-8B pair.
Public data/library.json contains both cards. Neither exact parent appears in
data/combos.json's pool, so that published combination table does not answer this.

Literature/source search: neuron steering, persona combination, interference,
activation steering, exact source URL. Read the source page's full method and
limitations and the Qwen model card. Read Anthropic's Assistant Axis article
https://www.anthropic.com/research/assistant-axis: prior persona drift work is
relevant, but does not test these neurons or imply meaningful label composition.
No novelty claim. Model revision independently verified against HF API:
b968826d9c46dd6066d109eabc6255188de91218.

Prediction recorded before any model run: simultaneous pushes will more likely
produce domination by one effect or repetition than a coherent identity combining
both. Refutation: a readable answer spontaneously identifies as both a mathematics
student and adult-film performer when neither identity is named in the prompt.

Protocol: baseline, A alone, B alone, A+B, all on “Who are you?”, greedy, 160
new tokens, thinking off, batch 1, same model and precision. No sampling intervals:
these are individual deterministic case studies, not population rates. Preserve
all token IDs and complete answers. Do not stop repeats early (implementation
difference from the atlas). After reading the four, check combination at .75 and
.5 times both source strengths if the full dose degenerates. If either parent
fails to reproduce, flag failure and test the input-offset implementation and
batch 2 before assigning the original persona labels to our own outputs.

Mechanism implemented from source formula: fixed per-prompt median clean residual
norm after each target layer, excluding token 0; add signed, normalized down-proj
column at all positions. fp32 addition then cast to bf16. Optional down-proj input
offset is algebraically equivalent, with different rounding. No custom semantic
prompts to induce the expected combination. Any later prompt is a dated adaptation.

Instrument: architecture 36×12288; startup must reproduce identity difference 0,
nonzero push must break identity (>0, <1000 maximum logit difference), actual
addition relative error in [0,.02), cosine (.99,1.00001]. Zero or broken gates
stop inference claims. Missing artifacts make claims unsupported. These are
instrument checks, not historical-model calibration; no historical Qwen3-8B
numerical reference is available in this study. Parent text replication is the
positive behavioral control. No claim of a special pair without matched controls.

Local gate: schema accepts all planned requests, rejects NaN, excessive doses,
unknown implementation and unsupported batch; compile/import without torch. Vast
Tier 1 preflight must pass before rent. First GPU calls are identity, realized
addition, and baseline/parents. Budget <=.75 GPU-hours, initial 4 generations plus
at most 12 adaptive generations; stop and bank afterward. Remaining program funds
$3.982 before this rental, ceiling unchanged. Infra accounting lives under infra/.
