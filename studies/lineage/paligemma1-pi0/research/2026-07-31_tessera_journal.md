# TESSERA — execution journal (live)

Append-only. Each entry: date · what changed · why · what is now open. Predictions are recorded
BEFORE the contrast that tests them. Never backfilled in batch.

Spec: `2026-07-31_tessera_program_spec.md` (branch `science/tessera`, worktree
`../ntm-frozen-gemma-tessera`, from `main` @ `47a299b`).

---

## 2026-07-31 — worktree, amendments, offline gate

**What changed.** Branch `science/tessera` cut from `main` @ `47a299b`; spec brought onto the
branch; nine pre-freeze amendments A1–A9 written into a new §15.

**Why.** Five came from reading the parents against their artifacts rather than their prose, and
four (A6–A9) from the autonomous-execution rule: an unspecified threshold is a spec defect to fix
before freeze, not a fork the executor may resolve at runtime.

The two that changed the design rather than the wording:

- **A2 (K1's roster).** `plenum_agg_fc`'s `law` block reads `n_units_fit = 24`,
  `faculties = [vqa, ocr, caption]`, `n_rows = 72`, and lists `pi0`/`pi05` under `excluded`
  ("no measured grid row / no census / no sim"). All four numbers the parent's retraction table
  reports for the grounding-excluded fit reproduce from this artifact (membership ΔLOO −0.004340
  p 0.5347 · ‖ΔW‖ −0.859324 p 0.9505 · similarity −0.091806 · r2_aug −0.995717). The parent labels
  that fit "n=26"; the artifact says 24. The slip changes no number, but the roster choice is
  load-bearing: `plenum_agg_final2`'s 26-unit population is 24 FTs **+ π0 + π0.5**, so fitting
  there would put K2's two sealed "out-of-family" predictions inside the fit population.
- **A1 (§0 item 1).** The spec assumed the U3 residual could be closed by reading a banked census.
  It cannot. `plenum_census.py:332` censuses the action expert with `_absolute_census`, whose
  `n_nonzero` is literally `len(rows)` (`:102`) — the matrix COUNT. So "the expert moves while the
  LM sits at zero" was never measured, and no film-checkpoint census exists at all.

**Offline gate (§9 step 2).** 18 weight-free checks, all green. Every check replays a known event
and every check has a partner that must come back negative — the overlap null on independent
subspaces, the noise predictor and the label permutation against the planted predictor, the
footprint's outside-subspace zero and its isotropic r/n reference, the n* ladder's right-censoring
on a capability that never breaks.

**Open.** Freeze pending on §0 item 1 (below) and P1.

---

## 2026-08-01 — §0 item 1: the U3 residual closes on the BUDGET branch, and turns up something else

**Prediction, recorded before the run** (module docstring of `tessera_u3.py`, five rules, two of
them VOID branches checked before the finding branch): the spec's expectation was rule **C**
(CONFIG-NOT-BUDGET) — expert moves, VLM bit-exactly frozen.

**What landed: rule B (BUDGET-STANDS).** U3's VLM half moves at every measured step.

| U3 step vs 512 | VLM tensors moved | VLM max abs Δ | expert moved | expert max abs Δ |
|---|---|---|---|---|
| 1024 | 547/604 | 2.875e-03 | 172/174 | 6.605e-03 |
| 2048 | 548/604 | 4.807e-03 | 172/174 | 8.987e-03 |
| 4096 | 547/604 | 5.768e-03 | 172/174 | 9.048e-03 |

Monotone growth in both compartments. **The spec's hypothesis is wrong: gradient does reach the
VLM.** PLENUM's §4.3 reading — that its zero is a statement about the budget rather than the
recipe — is not overturned by a frozen-VLM config, because the VLM is not frozen.

**What the same run turned up, unregistered.** This result and PLENUM's census cannot both be
about the same artifact. PLENUM censused `u3` → `s3://…/weights/lacuna_units/U3` and found the
whole VLM half bit-identical to PG1 (LM 0/126 matrices nonzero, vision 0/163, projector 0/1,
embedding 0/1 — 291 matrices at exactly zero). The film checkpoints move. Both are called "U3".

The banked unit's own manifest reads `kind: pg1_backbone`, `n_backbone_installed: 604` — and 604
is exactly the VLM key count this job measured. It is fp32/16.1 GB where the film checkpoints are
bf16/8.06 GB, and it was written 2026-07-28 01:50, before the film run (2026-07-30 00:03).

So the working reading is that `lacuna_units/U3` is the **pre-training construction** (PG1's 604
backbone keys installed into a π0 shell), not the 4096-step endpoint — which would make its
`rel_frob = 0.000000` true by construction and unable to support any statement about what training
consumed. **This is a hypothesis, not yet a result**: it is an observation from a run whose frozen
rules do not cover it, and it is being tested directly next (`tessera_u3ck`) rather than asserted.

**What is now open.** The direct three-way check: `lacuna_units/U3` vs film step 512 vs PG1. If the
banked unit equals PG1 exactly while film-512 does not, the reading above is confirmed and
PLENUM's §4.3 sentence needs a correction of a different kind than either party expected.
