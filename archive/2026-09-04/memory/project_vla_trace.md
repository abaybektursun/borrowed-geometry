---
name: project-vla-trace
description: "LIVE WAVE since 2026-09-04 — robot-FT traces in the language tower (ADL + J-lens) on the open Qwen3-4B-Instruct → Molmo2-ER → MolmoAct2 chain; brief at studies/vla-trace/README.md; pre-registration must be frozen before the first GPU-hour"
metadata:
  type: project
---

**The live research wave since 2026-09-04.** Brief, verified lineage, priors, nulls and rules:
`studies/vla-trace/README.md` — read it first, and read nothing from `studies/lineage/` except the two files
its §7 names.

Question: does robot-trajectory fine-tuning (the most constant-format fine-tune) leave readable traces in the
VLA's language tower on plain-text prompts — Minder…Nanda [[2510.13900]]'s Activation Difference Lens plus
the Jacobian lens (2607.15495), across Qwen3-4B-**Instruct** → Molmo2-ER → MolmoAct2 → per-embodiment
policies. Molmo2-4B is a sibling, not the parent: it is the no-robot control. MolmoAct2 keeps `lm_head`;
vocab 154624 vs 151936 (shared-prefix readouts only).

Status 2026-09-04: brief written, nothing run. Next: freeze SPEC.md (shuffled-Jacobian null, random-direction
null, sibling floor, position control, killing observation = no trace above the sibling floor), seed
MolmoAct2-Pretrain + one per-embodiment fine-tune, adapt `anthropics/jacobian-lens` to the Molmo
architecture (one engineering day), then ~1 GPU-h per endpoint on g6e.2xlarge.

MATS (Neel Nanda stream): form deadline was 2026-09-04 11:59pm PT with extension to Sept 11; the form
answers are written from this wave's first result. Lanes it sits in: "narrow-finetuning traces", "model
diffing", "J-Lens variants/limits".

**Why:** every axis of the lineage program was found published or circular; this is the one direction that
survived five full-text scoop checks. **How to apply:** run §4 of the brief before any compute; the field
produced 23 VLA-internals papers in 60 days — re-check the priors table before each launch.
See [[project-programs]] for the archive line and [[feedback-provenance-discipline]].
