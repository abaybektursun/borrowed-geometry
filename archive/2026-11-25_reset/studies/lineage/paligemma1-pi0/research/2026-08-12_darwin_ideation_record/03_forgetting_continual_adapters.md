# Lens 3 — continual-learning researcher: FORGETTING, ADAPTERS, FEWER DATA

## 3.1 Geometric replay (replay without the data)
The user's career observation: you must mix pretraining data or abilities die. Data mixing
is expensive (storage, license, epochs). Invention: replace the replay gradient with an
activation anchor — during FT add lambda * || Uᵀh - Uᵀh_base ||² on the CURRENT batch
(U = core32; h_base = frozen base activations). Keeps the conserved lane pinned without any
pretraining data. π0 (F8) is the poster child: its image energy FLOODED the core while its
multimodal readouts died — a core-anchor might have held the door open. First test: repeat
a known catastrophic-forgetter (refcoco-seg recipe, +42365 ppl!) with the anchor, measure
ppl retention + task score. A few GPU-h. THE most mission-central invention here.

## 3.2 Forgetting early-warning gauge (the pilot's instrument)
F8 turned a post-mortem into a live gauge candidate: per-token core-energy statistics are
O(1) to compute during training. Ship a training-loop callback: track image-token (or any
faculty's) core energy drift; alert/remix when it crosses a band. For robot labs
(π0-style co-training), this is a cheap dashboard number that might predict VLM loss
before an eval suite can. First test: replay π0-vs-π0.5 histories? Not available — instead
run the refcoco-seg FT and record the gauge vs ppl over checkpoints: does the gauge LEAD?

## 3.3 Context burning: 576-parameter adapters
F7: ICL shifts live in core32. Invention: distill a prompt/persona/task into a per-layer
BIAS confined to the core: b_l = U_l c_l, c_l in R^32. Total: 18x32 = 576 trainable floats.
Train c by matching the with-context activations (or with-context logits) on unlabeled
queries. If it works even partially, it is the smallest adapter format conceivable — a
"prompt burned into 576 numbers", composable (vector add), and it lives where gradient FT
cannot follow (no collision with any coexisting LoRA/full FT, by F1!). First test:
gemma-2b, one 16-shot task, train c on 256 queries, eval 0-shot+burned vs 16-shot. ~1 GPU-h.
JOY-PER-GPU-HOUR MAXIMUM. Also scientifically decisive for the ICL-core link (F7 causal).

## 3.4 Non-interfering adapter stacking (the core as demilitarized zone)
F1: gradient FT cannot write the core (Adam). 3.3 writes ONLY the core. Corollary: burned
context adapters and ordinary fine-tunes occupy DISJOINT subspaces — stack them freely,
provable non-interference at the weight level. Multi-tenant serving: base + per-customer
burned vector + per-domain LoRA, no crosstalk in weight space. Test = stack 3.3's adapter
on ft-vqav2, check both capabilities intact.

## 3.5 Fewer-data fine-tuning via highway warm restriction
If FT updates end up rank-8-highway anyway (F5), restricting the hypothesis space to the
highway from step 0 is a strong prior = better sample complexity (fewer data to reach the
same point, less room to overfit). Same harness as 1.1; measure few-shot-FT curves
(50/200/1000 examples) restricted vs free. This is LoRA's story but with a UNIVERSAL,
never-trained basis — if it matches LoRA at 1/10 data, that is a paper-grade result.
