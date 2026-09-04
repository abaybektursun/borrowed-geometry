# Neel Nanda MATS 12.0 — recommended problems + fit to our material

Fetched 2026-08-30 from his public advice doc (recommended-problems tab). Paraphrased, not verbatim.
Use this to position the application in HIS vocabulary.

## NOT interested in
Grokking · circuit-finding for its own sake · SAE hill-climbing / basic science of SAEs · toy
models on algorithmic tasks · very theoretical work · work only on old models (GPT-2, Pythia,
Gemma 2).

## His current lanes (his headers) and the problems under each

**Model forensics** — sketchy-behavior deep dives; forensics automation over transcripts; synthetic-
document fine-tuning to plant false beliefs for interp; eval-awareness characterization; weird-but-
benign behavior root-causing.

**Model biology — reasoning models** — CoT faithfulness (does reading CoT reveal the computation);
taxonomy of unfaithful CoT; thought-anchors / resampling; steganography in CoT; causal editing of
reasoning mid-generation.

**Model biology — interesting phenomena** — what models represent about the user; out-of-context
generalization (why narrow training shifts broad behavior); how concepts (truth, deception,
uncertainty, misalignment) are computed; how models resolve conflicts between instruction / prior
knowledge / context.

**Model biology — circuit analysis** — is a full attribution graph worth it vs simple hypothesis
tests; scale linear probes across all layers/positions; automate CoT aggregation analysis;
automate hypothesis generation; automate probe design.

**Objectively measuring interpretability** — **latent-knowledge elicitation (recover info a model
was trained on, using interp)**; understanding-based tasks; **model diffing (what changed in
fine-tuning)**; narrow-finetuning traces (why narrow FT leaves readable traces, deeper mechanism?).

**Science of model character** — character deep dives; what values a model holds and whether the
ranking predicts behavior; constitution adherence; interpret the "assistant axis."

**Improved interp methods** — J-Lens variants/limits; J-Lens vs logit/tuned lens; natural-language
autoencoders; NLA for hallucination removal; red-team emerging methods; activation-oracle work.

**Science of post-training** — model organisms of why data filtering fails; **which safety
properties come from pretraining vs SFT vs RL**; steer what's learned without changing data;
concept-ablation fine-tuning; reward-hacking detection benchmarks.

**Alignment training** — new principled SFT methods; OOD alignment generalization; metrics for deep
vs behavioral alignment; teaching by principles not demonstrations.

**Science of generalization** — why general misalignment is easier to learn than narrow (EM);
why one solution over another when both fit; does EM appear in real runs.

**Applied interpretability** — cheap probe monitoring; probe limitations (multi-token, long-context
false positives); prompt-injection robustness via mechanism; conditional steering; training-data
attribution via influence functions.

**Basic science** — reasoning-model internals; why CoT editing causes immediate correction; RL vs
distilled models; filler-token mechanism; steering fine-tuning; concept-driven generalization.

## Where OUR material fits (REPRICE / interface / pricing line)

DIRECT hits (named problems we can answer with owned material):
1. **Latent-knowledge elicitation** — REPRICE is exactly this: a fine-tune behaviorally deletes a
   capability, interp (cloze / probe / patching) recovers the content. His framing is "recover info
   the model was trained on."
2. **Model diffing** — the interface autopsy is a diff of intact vs readout-collapsed siblings to
   find the severed step.
3. **Stage-specific learning / science of post-training** — the pricing frame (what each training
   stage buys, priced) is his "which properties come from pretraining vs SFT vs RL," and
   "narrow-finetuning traces."

ADJACENT: conflicting-information handling; concept representations; out-of-context generalization
(swept — scooped).

NOT touched by us at all: reasoning models / CoT (the LARGEST part of his current list), model
character/values, J-Lens/NLA methods. His energy is visibly centered on reasoning + character +
forensics; our line sits in the quieter "measuring interp / science of post-training" lanes — real
and listed, not his hottest.

## Positioning takeaway
Submit the mechanistic knowledge-recovery slice under his own labels **latent-knowledge elicitation
+ model diffing**, with **science of post-training** as the frame. Do NOT pivot to reasoning/CoT —
no owned material there; starting cold is a worse bet than playing the REPRICE strength into a
named lane.
