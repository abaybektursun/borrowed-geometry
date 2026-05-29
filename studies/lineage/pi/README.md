# Physical Intelligence π lineage study — PLACEHOLDER (planned)

## Question

The PaliGemma lineage study established a per-component decomposition of "what is preserved
vs what is rewritten" when a heavily pretrained model is fine-tuned for a downstream task. The
same instrument-trinity discipline (controls beat null, sealed confirmation half, R_KL behavioural
faithfulness, controls + critic before W7 fold-in) extends naturally to **Physical Intelligence's
π / π0.5 VLA**, where the analogous question is:

> When π or π0.5 (a generalist VLA backbone built on a public VLM) is fine-tuned for a specific
> robot's end-to-end policy, what is preserved in the VLM backbone vs the action head vs the
> robot-grounded latents — and is the change re-weighting of existing features or installation
> of robot-specific ones?

## Planned workstream skeleton (analogous to PG)

- **A1-π** — per-component swap battery. Backbone vs action head vs robot tokeniser, scored
  against a closed-loop robot benchmark + an open-loop image-conditioned battery.
- **W1-π** — weight-diff. Backbone ΔW depth profile + action-head delta; expectation under
  H_reweight = uniform full-rank in the backbone, structured changes in the head.
- **W4-π / W9-π** — Delta-Crosscoder + Diff-SAE on backbone residuals before/after the robot
  fine-tune. The π VLM has no released SAEs ⇒ we train both instruments.
- **W5-π** — causal patching. Is robot-action behaviour driven by re-allocation of existing
  language-vision features, or by new robot-grounded features?
- **R_KL-π** — behavioural KL of the closed-loop policy under recon-patching at backbone L.

## Prerequisites (not yet started)

- Access to π / π0.5 weights (public or under-license) + a specific robot fine-tune for the
  before/after pair.
- A robot benchmark (sim or hardware) that scores closed-loop reliably; an image-conditioned
  open-loop battery for cheap iteration.
- AWS or equivalent compute (the `aws-pg` launcher generalises — rename to `aws-pi` and point
  at a per-study bucket).

## Status

NOT STARTED. This folder holds the umbrella + the planning artefacts when work begins.
