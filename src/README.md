# `src/` — borrowed-geometry (P1) code + the VLA-distillation track

**What this is NOT:** the active PaliGemma interpretability lineage. That work
(`studies/lineage/paligemma2`, `paligemma1-pi0`) lives entirely under `infra/` —
**`infra/` and `studies/` import nothing from `src/`** (verified). If you came here
looking for the W#/E# workstreams, you are in the wrong tree → see
[`../studies/lineage/README.md`](../studies/lineage/README.md) and [`../infra/README.md`](../infra/README.md).

`src/` holds two older code bodies, kept at canonical package paths because their
drivers import them as `src.*`:

## 1. Borrowed-geometry / NTM core — **historical (P1)**
The frozen-Gemma-substrate thesis. Driven by `scripts/*.py` and the experiments now
**archived in [`../ntm/`](../ntm/)** (artifacts: `ntm/experiments`, `ntm/results`, `ntm/paper`).
Code split note: the P1 *artifacts* are in `ntm/`; the P1 *code* is still here (full move deferred).

- Core: `ntm.py`, `backbone.py`, `adapter.py`, `model.py`, `task.py`, `instrument.py`,
  `lime_router.py`, `attn_gcn.py`, `per_head_extractor.py`, `mechanism_snapshot.py`,
  `ablation_eval.py`, `constants.py`, `optimizations.py`, `pong_task.py`
- Subpackages: `agents/`, `models/`, `tasks/`, `walker2d/`
- Training entrypoints (run as scripts, not imported): `train.py`, `train_d4rl.py`,
  `train_ogbench.py`, `train_iql_ogbench.py`, `train_hiql_ogbench.py`, `train_minigrid.py`,
  `train_multitask.py`

## 2. VLA-distillation track
Distill a frozen-substrate teacher into a student; driven by
[`../infra/modal_distill.py`](../infra/modal_distill.py) + `../infra/modal_vla.py` (run as repo
code inside the Modal container, not imported by `infra/` at module level).

- `vla/`, `distill_trainer.py`, `distill_losses.py`, `embed_teacher.py`, `embed_student.py`,
  `embed_trainer.py`, `student_transformer.py`, `contrastive_data.py`, `infonce.py`

---
**Provenance:** none of the above is part of the generation-firewalled lineage study. Do not wire
`src/` modules into `infra/pg` or the `studies/lineage` work without a deliberate reason.
