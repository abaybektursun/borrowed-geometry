# TESSERA — execution journal (live)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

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

---

## 2026-08-01 — the U3 result, in full, and what the rule got wrong

**§0.1 verdict: BUDGET-STANDS (rule B).** Both film units move their VLM half monotonically:

| step vs 512 | U3 vlm moved | U3 vlm med rel-Frob | U3c vlm moved | U3c vlm med rel-Frob |
|---|---|---|---|---|
| 1024 | 547/604 | 2.567e-03 | 549/604 | 1.503e-03 |
| 2048 | 548/604 | 3.437e-03 | 553/604 | 2.844e-03 |
| 4096 | 547/604 | 4.273e-03 | 556/604 | 3.392e-03 |

Experts move too (172/174 throughout). The spec's CONFIG hypothesis is dead: gradient reaches the
VLM. Unregistered and worth a look later — U3's VLM moved *more* than U3c's by step 4096
(4.27e-3 vs 3.39e-3), which is the opposite of what an extra VL loss would naively predict.

**§0.1b: the frozen rule returned THIRD-ARTIFACT, and the rule was wrong.** `banked_vs_pg1` came
back `identical = false` — but with `max|Δ| = 0.0` and median rel-Frobenius `0.0` across 603 shared
keys, and exactly ONE key counted as moved. That key went through the shape-mismatch branch, which
v1 counted as movement. It is the documented 257216-vs-257152 embedding padding
(`lacuna_shell` AMENDMENT-2) — an architectural difference between every PaliGemma checkpoint and
every policy checkpoint, carrying no information about training.

So the rule turned a known key-shape convention into a verdict. Fixed **before the freeze**, since
this is a freeze-blocking checklist item and not a frozen TESSERA test: shape differences are now
recorded separately from value movement, and the v1 verdict stays on the record rather than being
overwritten. Re-running as `tessera_u3ck2`.

**Predictions recorded before that re-run:** on the amended rule, CONSTRUCTION fires — banked ≡ PG1
on all 602 comparable tensors while film@512 differs at 2.69e-3.

## 2026-08-01 — K3's estimand gap (A10) and its readout (A11)

Two decisions the spec left to the executor, resolved as pre-freeze amendments rather than at
runtime:

- **A10.** §2 K3 never says what the removal rank is removed FROM. QUORUM's n* is always "rank
  removed from the write that CREATED the capability" — and VQA was created by the install hop, not
  by the π0.5 hop. Removing the π0.5 write would move π0.5 back toward PG1 and *raise* VQA, so the
  naive reading is backwards rather than merely different. Both arms now remove rank from the same
  install write and differ only in which unit is scored, which also makes the read sharper: same
  n* ⇒ π0.5's retained VQA rides the directions the install created; different n* ⇒ it re-encoded.
- **A11.** K3 keeps QUORUM's own readout rather than the forced-choice one §2 names, because
  ρ_break, `MIN_GAIN_FULL` and the planted-rank-1 band were all calibrated on it. Frozen thresholds
  over a swapped readout is importing one instrument's calibration into another.

**Built and committed.** `tessera_core`, `tessera_offline` (18/18), `tessera_s_core`, `tessera_u3`,
`tessera_u3ck`, `tessera_k1_banks`, `tessera_k1_fit`, `tessera_crosscoder`, `tessera_x`,
`tessera_k24`, `tessera_k3`, `tessera_aggregate`. The aggregator dry-runs to 8/9 PENDING with only
the offline gate present, which is the honest state.

**Open.** Preflights in flight: `tessera_k1_pre` (vqa/L0, gating ~50 GPU-h), `tessera_s_smoke`
(3 FTs × 1 layer), `tessera_u3ck2`. Full-scale S / K1 / X / K3 launch when their preflights are green.

---

## 2026-08-01 — §0 item 1 CLOSED: the map's `u3` is the pre-training construction

`tessera_u3ck2`, amended rule, prediction recorded above and **hit**:

| comparison (VLM half) | comparable tensors | moved | max abs Δ | median rel-Frob | identical |
|---|---|---|---|---|---|
| banked `lacuna_units/U3` vs PG1 | 602 | **0** | **0.0** | **0.0** | **yes** |
| film@512 vs PG1 | 602 | 602 | 9.5416e-01 | 2.691971e-03 | no |
| film@4096 vs PG1 | 602 | 602 | 9.5416e-01 | 5.277466e-03 | no |
| banked vs film@512 | 604 | 604 | 9.5416e-01 | 2.688692e-03 | no |
| banked vs film@4096 | 604 | 604 | 9.5416e-01 | 5.272614e-03 | no |

The one shape-differing key is exactly the one predicted: `language_model.embed_tokens.weight`,
[257216, 2048] in PG1 against [257152, 2048] in the policy — `lacuna_shell` AMENDMENT-2's padding.

**Verdict: CONSTRUCTION.** The banked unit is PG1's backbone bit-exactly. The map's `u3` weight
cells therefore describe the **pre-training construction**, not the 4096-step endpoint.

**What this corrects in the parent.** PLENUM §4.3 reads: *"at 4096 steps U3 loses none — its LM is
byte-identical to PG1 (`rel_frob = 0.000000`) while u3c's moved 0.35%. There is nothing for
co-training to have spared. Reporting `H_recipe-causal` unsupported here would mean 'neither arm
consumed anything at this budget', which is a statement about the budget, not about the recipe."*

That `rel_frob = 0.000000` is true **by construction**, not by training: it was measured on the
initialisation. The trained U3 moves its VLM at every checkpoint (median rel-Frobenius 4.27e-3 by
step 4096, 547/604 tensors). So the sentence is not a statement about the budget either — it is a
statement about which artifact was censused. `H_recipe-causal` remains unadjudicated, but for a
different reason than the parent gives, and the u3 weight/geometry cells on the map need re-scoping
to "the pre-training construction" or re-measurement against the film endpoint.

Both readings stay on the record: the v1 rule returned THIRD-ARTIFACT off the single padded-embedding
key, and that verdict is not deleted.

**§0 checklist item 1 is CLOSED.** Freeze now blocks only on P1 (crosscoder port preflight).

---

## 2026-08-01 — Arm S smoke: the Haar null verifies, and a confound appears (A12)

**Smoke roster: 3 FTs × layer 0 only. NOT the registered test.** Its value is in three things it
showed.

**1. The Haar null is arithmetically correct.** Drawn means match the analytic r/n exactly:

| ambient n | drawn mean | analytic r/n | p97.5 |
|---|---|---|---|
| 2048 | 0.031237 | 0.031250 | 0.032481 |
| 16384 | 0.003911 | 0.003906 | 0.004098 |

**2. P-S1 fired correctly.** At a 3-unit roster the consensus Gram's bottom eigenvalues sit at fp64
noise (`real = 0.0, null_mean = 0.0, null_std = 0.0, z = nan`), 1 of 2 q/k matrices reads
beyond-null, and the control returns **VOID-INSTRUMENT** — refusing to interpret the 26-unit number
because the 24-unit control did not reproduce the known core. That is the control doing its job on
a roster that is not the instrument. Noted for the full run: a `nan` z currently reads as
`AT_NULL`, which is fail-safe but silent.

**3. Every cross-hop overlap read 4–5× above the Haar band** — and that is where the confound is.

| pair | n | median overlap | Haar p97.5 (n=2048) |
|---|---|---|---|
| install~pi0 | 7 | 0.15932 | 0.032481 |
| install~pi05 | 7 | 0.13246 | 0.032481 |
| pi0~pi05 | 7 | 0.17383 | 0.032481 |
| install~ft24 | 6 | 0.17115 | 0.032481 |
| pi0~ft24 | 6 | 0.15596 | 0.032481 |
| pi05~ft24 | 6 | 0.11737 | 0.032481 |

Every matrix of every pair labelled SHARED-CHANNEL. The three hop–hop pairs involve no FT roster at
all, so this is not a small-n artifact of the 3-FT reference.

**This is exactly when to scrutinise harder, not celebrate.** The obvious alternative: *all* large
writes on these models may concentrate in the same activation-dominant directions, in which case
any two writes overlap far above Haar for a reason with nothing to do with the lineage. Haar is
uniform on the sphere and cannot see that; it is the wrong null for this alternative. CLEAVE and
QUORUM already found writes to be energy-located, which makes the alternative the *likely* one.

**Amendment A12, registered and implemented BEFORE the full run.** Unrelated FT writes share the
energy structure but not the task, so their pairwise overlap distribution is the achievable null.
SHARED-CHANNEL now requires clearing the unrelated-FT reference as well as Haar; between the two
nulls the cell is labelled **ENERGY-ALIGNED**, a census statement rather than a lineage claim.
8 FTs give 28 reference pairs per matrix.

**Open.** A12 smoke (`tessera_s_smoke2`) in flight; full Arm S launches on green. K1 preflight
`tessera_k1_pre3` in flight at operator scale after the bf16-FD-floor fix.

---

## 2026-08-01 — A12 kills the shared-channel reading. It was the energy confound.

`tessera_s_smoke2` (4 FTs, layer 0, 6 reference pairs per matrix). Same overlaps as before, second
null now applied:

| pair | n | median overlap | SHARED | ENERGY-ALIGNED | disjoint |
|---|---|---|---|---|---|
| install~pi0 | 7 | 0.15932 | **0** | 7 | 0 |
| install~pi05 | 7 | 0.13246 | **0** | 7 | 0 |
| pi0~pi05 | 7 | 0.17383 | **0** | 7 | 0 |
| install~ft24 | 6 | 0.19857 | **0** | 6 | 0 |
| pi0~ft24 | 6 | 0.16563 | **0** | 6 | 0 |
| pi05~ft24 | 6 | 0.12565 | **0** | 6 | 0 |

The unrelated-FT reference distribution BRACKETS the cross-hop overlaps rather than sitting under
them:

| matrix | FT–FT median | FT–FT p97.5 | cross-hop range |
|---|---|---|---|
| `layers.0.mlp.gate_proj.weight` | 0.20597 | 0.34451 | 0.126 – 0.199 |
| `layers.0.mlp.up_proj.weight` | 0.20524 | 0.32334 | 0.126 – 0.199 |
| `layers.0.mlp.down_proj.weight` | 0.07558 | 0.12939 | 0.126 – 0.199 |

**Two unrelated fine-tunes overlap each other as much as the install hop overlaps the VLA hops.**
So the 4–5× excess over Haar is not a property of the lineage at all — it is the property CLEAVE
and QUORUM already established, that writes are energy-located, showing up in a statistic whose
null could not see it.

Had the Haar-only version shipped, Arm S would have reported a novel lineage-wide shared write
channel on 126 matrices × 6 pairs, with a clean CI and a null it beat by 5×, and it would have been
wrong. The Haar null is *correct arithmetic* — its drawn mean matches the analytic r/n to four
decimals — and still the wrong null for the question. A verified null is not a sufficient null.

Recorded as the smoke reading, at smoke scale, not as Arm S's verdict. The full run decides.
`H_hop-disjoint`'s registered kill condition now requires clearing BOTH nulls.

---

## 2026-08-01 — P4 diagnosed: the FD leg is uninformative in bf16, and why

Four preflight rounds on `tessera_k1_banks` L0/vqa. The operator itself is healthy throughout:
`k_stiff = 902`, materialization fidelity **9.71e-16** against a 1e-8 assertion (eight orders of
margin), `base_ppl = 22.42582860877315` digit-exact on every load. `spikes = 0` at preflight item
counts, expected at n_op = 16.

**The FD certify never ran, at any step size.** `fd_rel` pinned at exactly 1.0000 for
h_rel ∈ {1e-3, 5e-2, 0.25}, with `q_fd = 0` exactly. Reading `specter_core.make_residual_injector`
(:109-117) gives the mechanism: the hook does `hs + d.to(hs.dtype)` where `hs` is **bf16**. The
probe is a unit vector spread over d = 2048, so each component carries ~1/√2048 ≈ 0.022 of the
norm; at `eps = 0.05·rms` and h_rel = 0.25 the per-component perturbation is ~2.7e-4 relative to
the hidden state, against bf16's mantissa resolution of 2⁻⁸ ≈ 3.9e-3. The addition rounds back to
`hs` bit-for-bit. The logits are identical, KL is exactly 0, and rel = |q − 0|/|q| = 1.

So the perturbation has a meaningful NORM and no representable per-component effect. This is the
bf16 differencing floor SPECTER measures and documents, showing up as exact zero rather than as
noise — and it is why `specter_gate0`'s frozen `fd_cfg` marks the vqa leg `gated = False`.

**Recorded as UNINFORMATIVE, not as a measured floor.** A floor is a number; this is the absence of
one. `fd_uninformative` now flags it explicitly, and the two earlier readings ("rel = 1.0 is the
bf16 floor") are corrected: they were the absence of a measurement, not a small one.

**What certifies the bank instead**, and it is genuinely measured: the dense vᵀQv against the
closed-form spectral completion, at 9.71e-16. That is a property of THIS operator.

**Two bugs fixed alongside.** The per-layer report copied a FIXED key tuple, so every new FD
diagnostic read back `None` in `metrics.json` — indistinguishable from "not measured" and actually
"not copied". And `fd_probes` never reached the artifact at all.

**OPEN, named, not worked around.** §5 P4's own remedy is "bf16-floor artifacts → recompute fp32".
The live FD certify requires an fp32 forward (PG1 fp32 ≈ 12 GB, feasible on an L40S). Until that
runs, K1's banks are certified on materialization fidelity and Lanczos convergence only, and the
result doc must say so in those words rather than claiming a certified operator.

---

## 2026-08-01 — Arm S full run in flight; P-S1 passes at full roster

First full-scale run of the program. `tessera_s_full` died at 51 min on a truncated HF body
(3993576014 of an expected 4999820608 bytes). A 26-unit sweep pulls ~300 GB from the Hub, so that
is expected rather than exceptional; a bounded retry now sits at the download boundary — the one
carve-out the no-try/except rule allows — deleting the partial snapshot before re-fetching so two
partial bodies can never splice, and re-raising after 4 attempts. `tessera_s_full2` relaunched.

**P-S1 PASSES at the 24-unit roster, decisively.** Every q/k matrix so far reads
`BEYOND_NULL_below` with z between −139 and −721. Example, `layers.14.self_attn.q_proj` at k=128:

    real 0.001098911  ·  null 0.002374179 ± 1.770e-06  ·  z = −720.6  ·  null p2.5 0.002370491

So the 24-unit consensus reproduces `invariant_core`'s core through this pipeline, which is what
licenses reading the 26-unit number at all. The same control returned VOID-INSTRUMENT at the 3-unit
smoke, where the Gram's bottom eigenvalues sat at fp64 noise. A control that fires in one regime
and passes in the other is doing its job in both.

`H_core-survives` is not yet answered — that needs the n26 column, which lands with the run. The
local watch was killed mid-run and the instance kept going (self-terminating via its own reaper);
re-attached with `pg watch`, which resolves the instance from the s3-prefix tag.

---

## 2026-08-01 — a rate misread, corrected; and the incremental-save defect

**Corrected projection.** I briefly read Arm S as running at ~1 matrix/hour and concluded it would
overrun its reaper by 2×. That was wrong, from comparing two monitor ticks separated by an unknown
interval. The real rate: the last completed matrix is `layers.17.self_attn.q_proj`, and because the
core keys sort LEXICALLY (layers.0, .1, .10–.17, then .2–.9) that is position **20 of 36**, not
near the end. 20 matrices in ~5.1h of compute after ~1.5h of downloads = **15.3 min/matrix**.
Projected total ≈ 21.6h against a 23.3h budget. Tight, inside, and not worth discarding 6.6h of
completed work over. Left running.

**A real defect found while checking, fixed for every future run.** `tessera_s_core` wrote
`metrics.json` ONLY at the end, so a reaper kill or late crash on a 20-hour sweep would have lost
everything. The report dict is now bound before the loops, `core[label]` rebound after EVERY
matrix, `_w()` flushed after each matrix and each overlap pair, and a `stage` field records how far
a partial artifact got. This is the incremental-save lesson the program already paid for once. The
in-flight run predates the fix and carries the risk; a re-run inherits it.

**P1 (freeze-blocker 2) written and launched.** Planted-feature synthetic pair, ground truth
64/(512+64) = 0.1111 exactly. Pass rule frozen two-sided per A8 — recovered ∈ [planted/2,
planted×2] AND fvu_after < 0.5 — plus a negative control (identical sides) whose recovered fraction
is the instrument's manufactured floor and must fall below the planted pair's. Asserts on non-PASS,
so Arm X cannot proceed on a broken port.

First launch died in 548s on `ModuleNotFoundError: wandb` — `dictionary_learning/training.py`
imports it at module top even at `use_wandb=False`, and the env AMI does not carry it. This is a
documented infra gotcha; `diff_harvest.ensure_wandb` is the documented idempotent fix and is now
called before the trainSAE import. Relaunched. Seventh preflight defect, caught in 9 minutes of GPU
rather than inside Arm X's 150 GPU-h.

---

## 2026-08-01 — P1 FAILS. Arm X is blocked, and the attribution is genuinely open.

`tessera_x_p1b`, planted arm:

    planted emergent fraction = 64/(512+64) = 0.111111
    recovered                 = 0.0000
    fvu_after                 = 0.0000
    n_live                    = 32768  (the ENTIRE dictionary)

Frozen rule (A8): recovered ∈ [0.0556, 0.2222] AND fvu_after < 0.5. The bracket fails. **P1 =
FAIL ⇒ Arm X is BLOCKED** by §5 P1's own pre-committed response ("port drift → halt-fix"). No Arm X
number may be read, and the freeze does not clear on this leg.

**What is NOT yet established is whether the port or the PLANT is at fault.** Both are live and I
am not guessing between them:

- *Port hypothesis.* The relative-decoder-norm classifier should give an after-only atom a
  before-decoder norm of ~0 and hence r ≈ 1 ⇒ emergent. Getting exactly 0.0000 emergent on an 11%
  plant would be the port failing to reproduce the estimator.
- *Plant hypothesis.* My synthetic pair is `after = before + extra` — the shared component is
  BIT-IDENTICAL across sides. Two real models never relate that way. A crosscoder can then explain
  both streams with one shared code and place every latent at r ≈ 0.5, which is exactly what
  `n_live = 32768` and `fvu_after = 0.0000` suggest: 576 atoms in a 32768-wide dictionary with
  k = 100 is a trivially over-complete problem, reconstructed perfectly, with no pressure to
  allocate after-only latents. If so the plant is not a valid analogue of the real contrast and the
  gate is failing on its own construction.

Also seen and not yet chased: `Error during final validation: object of type 'NoneType' has no
len()` from the trainer — non-fatal, but it means the library's own end-of-training validation did
not complete, and that has to be ruled out before either hypothesis is accepted.

**The gate did its job.** It refused to certify a port on which 150 GPU-h of Arm X was about to be
spent. The next step is to determine WHICH of the two hypotheses holds — the cheapest discriminator
is to shrink the dictionary toward the true atom count (so allocation is contested) and to build
the before stream from a DIFFERENT draw of the shared coefficients rather than the identical one —
not to relax the bracket.

**Do not read this as "the port is broken."** It is "the port is not yet certified", which is a
different and weaker claim, and it is the one the artifact supports.

---

## 2026-08-01 — the P1 discriminator refutes MY hypothesis, and exposes a third

Dictionary-width sweep on the same plant (verdict rule frozen before the run):

| dict_size | emergent | n_live | fvu_after | planted |
|---|---|---|---|---|
| 1024 | 0.0000 | 1024 | 0.0000 | 0.1111 |
| 2048 | 0.0000 | 2048 | 0.0000 | 0.1111 |
| 4096 | 0.0000 | 4096 | 0.0000 | 0.1111 |
| 32768 (port default) | 3.05e-05 | 32768 | 1.49e-05 | 0.1111 |

**The over-completeness hypothesis is dead.** At dict = 1024 the dictionary is only 1.8× the 576
true atoms — allocation is thoroughly contested — and emergent is still exactly zero. My "57×
over-complete" reading of the registered P1 failure was wrong.

**The frozen rule's verdict is therefore PORT**: emergent stays at zero at every width, so the port
does not reproduce the estimator and Arm X stays blocked. That verdict stands as computed.

**But a THIRD hypothesis exists that this discriminator was not designed to separate, and I did not
register it in advance.** My plant is **noiseless and exactly linear**: `after = before + extra`
with no noise anywhere. `fvu_after = 0.0000` at EVERY width says the crosscoder found an EXACT
factorization each time. In a noiseless over-determined linear system there are many exact
factorizations and nothing selects the one whose latents are cleanly after-only — the objective is
already at its floor. Real activations are neither noiseless nor exactly linear, so the plant may
be degenerate in a way that has nothing to do with dictionary width and nothing to do with the
port. `lost_fraction = 0.0` alongside `emergent = 0.0` is consistent with this: the classifier
finds no side-specific latents in EITHER direction, which is what an arbitrary exact factorization
would produce.

Recorded as an unregistered post-hoc hypothesis, NOT as a reinterpretation of the frozen rule. The
rule said PORT; I am reporting PORT, and separately flagging that the discriminator's design cannot
distinguish PORT from DEGENERATE-PLANT.

**The next test, and it must be pre-registered before it runs:** add per-token noise to both
streams so the factorization is no longer exact, and re-run the width sweep. If emergent recovers
with noise, the plant was degenerate and the port is fine. If it stays at zero with a non-zero FVU,
the port genuinely does not reproduce the estimator.

**Arm X remains BLOCKED either way.** No Arm X number may be read until P1 passes, and the freeze
does not clear on this leg. This is the gate working: it has now cost ~25 minutes of GPU and
prevented 150 GPU-h from running on an instrument whose behaviour on a known answer is unexplained.

---

## 2026-08-01 — P1 attribution resolved: PORT. Arm X stays blocked.

Pre-registered noise test, rule frozen before the run, VOID branch checked first:

| dict_size | emergent | fvu_after | planted | VOID threshold |
|---|---|---|---|---|
| 1024 | 0.0000 | 0.0744 | 0.1111 | 0.01 |
| 4096 | 0.0002 | 0.0705 | 0.1111 | 0.01 |
| 32768 | 0.0002 | 0.0623 | 0.1111 | 0.01 |

`fvu_after` is 6–7× the VOID threshold at every width, so the noise bit and no exact factorization
exists. **Verdict: PORT** — emergent stays below planted/2 at every width with a live FVU.

**Both alternatives are dead.** Over-completeness was refuted by the width sweep (emergent exactly
0 at dict = 1024, 1.8× the true atom count). Noiseless exact factorization was refuted here. What
remains is that the port does not reproduce the estimator on a known answer.

**Arm X is BLOCKED.** §5 P1's pre-committed response is halt-fix, and no Arm X number may be read.
The freeze does not clear on this leg. Cost so far: ~35 min of GPU, against the 150 GPU-h Arm X
would have consumed on an instrument that cannot recover a planted 11% emergent fraction.

**Where the fault must lie, and why that matters beyond TESSERA.** The shared estimator
`infra/pg/delta_crosscoder.py` — `decoder_norms`, `CrosscoderFeatureStats`, `classify_features` —
is REUSED, not ported; only `train_crosscoder` / `code_stats` / `fvu` are the new pg port. So:

  * if the defect is in the PORT, it is mine and TESSERA-local;
  * if it is in the REUSED estimator, it also bears on the PG2 W4 "no new features" verdict, which
    rides the same classifier.

Those are very different consequences and the artifact does not yet distinguish them. **The next
test must be pre-registered before it runs** and is cheap: feed `classify_features` a SYNTHETIC
decoder weight with a known after-only block — no training at all — so the estimator is exercised
in isolation from the port. If it recovers the planted fraction, the defect is in the port's
training/stats path; if it does not, it is in the shared estimator and the finding is larger than
TESSERA.

**Not asserting the larger reading.** "The reused estimator may be implicated" is a hypothesis with
a cheap decisive test, not a result. It gets the test before it gets stated as anything more.

---

## 2026-08-01 — the reused estimator is CLEAN; the P1 defect is localized to the new port

Pre-registered estimator-isolation test (no training, no port — the decoder weight is CONSTRUCTED
with a known after-only block, so only the REUSED half is exercised):

    planted emergent fraction  456/4096 = 0.111328
    recovered                            0.111328   (exact)
    counts                               {shared: 3640, emergent: 456, lost: 0, dead: 0}
    mirror (planted LOST block) recovered 0.111328   (exact)

**ESTIMATOR-OK** under the frozen rule. `delta_crosscoder.{decoder_norms, CrosscoderFeatureStats,
classify_features}` does exactly what it claims on a known answer, in both directions.

**This closes the question that reached past TESSERA.** The PG2 W4 "no new features" verdict rides
this classifier; the classifier is sound, so nothing in P1's failure bears on it. The earlier
flag — "the reused estimator may be implicated" — is discharged, and it was right to test it rather
than leave it standing as an insinuation.

**The defect is localized to `tessera_crosscoder.{train_crosscoder, code_stats, fvu}` — the NEW pg
port, i.e. mine.** Arm X stays BLOCKED until it is found and P1 passes. Offline gate now 20/20.

Total cost of the P1 investigation: ~45 min of GPU plus a local test, against the 150 GPU-h Arm X
would have spent on an uncertified instrument. Three hypotheses were entered and two were killed by
measurement rather than by argument: over-completeness (width sweep), noiseless exact factorization
(noise test), leaving the port. The estimator was then cleared on its own.

---

## 2026-08-01 — the port defect, localized from data already banked

`pair_fractions` returns `rel_norm_hist`, so the P1 noise artifact already carried the diagnostic —
no new compute needed.

| dict_size | mass in r ∈ [0.48, 0.52) | tail beyond 0.56 |
|---|---|---|
| 1024 | 73.0% | ~3% |
| 4096 | 93.5% | ~1% |
| 32768 | 99.3% | ~0.2% |

r = ‖W_dec[after]‖ / (‖W_dec[before]‖ + ‖W_dec[after]‖), so **r ≡ 0.5 means the two decoder layers
carry near-identical per-latent norms**. Shared atoms SHOULD sit at 0.5 — that is correct behaviour
for a feature both streams use. The 456 planted after-only atoms should sit at 1.0, and none does.
The classifier, which the isolation test proved exact, simply has no signal to classify.

Note the width trend: the spread WIDENS as the dictionary narrows (73% central at 1024 vs 99.3% at
32768, with a real tail to 0.6 at 1024). So the decoder layers do separate a little when allocation
is contested — the mechanism is not a hard tie, it is insufficient separation.

**The defect is in the port's TRAINING path**, not in `code_stats` or `fvu` (reconstruction is
healthy at FVU ≈ 0.06) and not in the estimator. Candidate mechanisms, untested and listed in the
order they should be checked: (a) `BatchTopKCrossCoder` initialises `W_dec[0] == W_dec[1]` and 4000
steps at lr 1e-4 does not separate them for single-stream atoms; (b) the `activation_mean` /
`activation_std` normalisation I pass per layer removes the after-only mean before the AE sees it;
(c) a trainer-config key the port sets differently from the source. The cheapest next test is to
read `W_dec[0] − W_dec[1]` at init and after training.

**A question this raises about the PARENT, to be tested and not asserted.** PG2's W4 reported
"no new features" using this same classifier. If a crosscoder trained this way puts ~all latents at
r ≈ 0.5, then an emergent fraction of ~0 is what it would report REGARDLESS of whether new features
exist — the same signature seen here. W4 did run its own N4 shuffle null and a ≥3-width control,
which is real protection; and its `rel_norm_hist` was banked precisely to answer "is emergent=0
robust, or is there an after-dominant bump below the 0.9 cut?". **So the check is cheap and
decisive: read W4's banked `rel_norm_hist` and see whether its mass also sits at 0.5.** Until that
is read, this is a question, not a finding, and TESSERA asserts nothing about W4.

**Where the W4 check lives (named, not run).** W4's artifacts are NOT on the S3 `pg-lineage`
bucket — that backend holds the later workstreams (E/W6/W9–13/graft). W4 is an early workstream and
its outputs are on the **Modal `pg-results` volume** (`/vol/results/w4_crosscoder/`, per
`modal_pg_w4_crosscoder.py`'s own output path). Reads from that volume are free. The single check
is: pull its per-layer `rel_norm_hist` and see whether the mass sits at r ≈ 0.5 as it does here.

This is not a firewall violation. §0's firewall says PG2 results enter TESSERA as VERDICTS, never
as thresholds — reading a parent's banked histogram to audit whether its instrument had range is
auditing, not importing a cut. Nothing from W4 becomes a TESSERA number either way.

Left as the explicit next action rather than done, because it needs Modal auth this session did not
have set up. Recorded so it cannot quietly become "we wondered about it once".

---

## 2026-08-01 — CORRECTION: the port is faithful; the defect is in the SHARED training path

I recorded above that the P1 defect is "localized to `tessera_crosscoder.{train_crosscoder,
code_stats, fvu}` — the NEW port, i.e. mine." **That attribution was wrong, and I did not check it
before asserting it.** Diffing the port's trainer config against the source key by key:

| key | source | port |
|---|---|---|
| trainer, steps, activation_dim, dict_size, k, layer, num_layers, lr, warmup_steps, seed, device | — | **identical** |
| activation_mean / activation_std | `stack.mean(0)` / `stack.std(0).clamp_min(1e-6)` | **identical** |
| `lm_name` | `"gemma-2-2b__paligemma2-3b-pt"` | `"tessera-pair"` |
| `wandb_name` | `f"deltacc_L…"` | `f"tessera_L…"` |

The only two differences are display labels. **The port is faithful**, so the source config run on
this plant would produce the same r ≈ 0.5 collapse. The behaviour belongs to the shared
`BatchTopKCrossCoderTrainer` path, not to anything TESSERA added.

**What changes.** Arm X stays BLOCKED — unchanged. But the W4 question gets materially sharper: W4
used this same trainer, this same config, and this same classifier. If the trainer parks all latents
at r ≈ 0.5, "no new features" is what it reports either way.

**What does NOT change, and is the reason this is still a question.** My plant may be
unrepresentative of real paired activations in some way noise did not fix — W4 ran on real
before/after streams from two models, not on a synthetic mixture. The trainer could separate decoder
layers perfectly well on real data and fail only on this construction. That possibility is live and
it is exactly why the decisive test is reading W4's own banked `rel_norm_hist`, not reasoning from
my plant.

**Standing conclusion, stated at the strength the evidence supports:** on a synthetic planted pair
with a live FVU, the shared crosscoder training path does not produce side-specific decoder norms
at any width, and therefore cannot recover a planted emergent fraction. Whether that extends to real
paired activations is untested. TESSERA still asserts nothing about W4.

---

## 2026-08-01 — the r≈0.5 collapse is a LEARNING-RATE artifact, not structural

Pre-registered budget sweep (planted 0.1111, bar = planted/2 = 0.0556, VOID if fvu ≤ 0.01):

| steps | lr | emergent | fvu_after |
|---|---|---|---|
| 4000 | 1e-4 (port default) | 0.0002 | 0.0623 |
| 20000 | 1e-4 | 0.0002 | 0.0530 |
| 4000 | **1e-3** | **0.0398** | 0.0758 |
| 20000 | 1e-3 | *(running)* | |

**Steps do nothing; learning rate does everything.** 5× the steps at lr 1e-4 leaves emergent
bit-identical at 0.0002 while FVU improves 0.0623 → 0.0530 — the extra training worked, and did
none of that work on separating the two decoder layers. 10× the learning rate moves emergent 200×,
from 0.0002 to 0.0398, at comparable FVU.

So the collapse is **not** structural to the trainer. At `CC_LR = 1e-4` the decoder layers simply do
not separate within any step budget tried; at 1e-3 they begin to. The final arm decides whether the
frozen bar is cleared.

**This bears directly on the W4 question, and now with a mechanism rather than a suspicion.** W4 ran
this trainer at this same `CC_LR = 1e-4`. If that learning rate cannot separate decoder layers even
on a pair with a PLANTED 11% emergent fraction, then "no new features" is what the instrument
reports at that setting regardless of the truth. That is no longer "the same signature appeared";
it is "the parameter W4 used is the one that suppresses the signal, demonstrated on a known answer."

**Still not asserted about W4.** Real paired activations are not this plant, and W4's own N4 shuffle
null and ≥3-width control are real protections that this synthetic pair does not replicate. The
decisive read remains W4's banked `rel_norm_hist` (Modal `pg-results` volume): if its mass also sits
at r ≈ 0.5, the verdict was instrument-limited; if it spreads, W4 separated fine on real data and
only this plant is fragile. One read, and it settles.

**For TESSERA:** if the last arm clears the bar, Arm X proceeds at the winning setting and the
deviation from A9's frozen `CC_LR` is recorded as an amendment — the amendment is REQUIRED because
A9 froze 1e-4 from the port source, and changing it after seeing a preflight is exactly the kind of
move that has to be visible.

---

## 2026-08-01 — P-S1 COMPLETE (108/108); first n26 matrices; PREDICTION RECORDED BEFORE THE REST

**P-S1 passed on every cell.** All 36 q/k matrices × 3 k-values = 108/108 read `BEYOND_NULL_below`
on the 24-unit roster. The pipeline reproduces `invariant_core`'s core without exception, so the
26-unit column is licensed to be read. The same control returned VOID-INSTRUMENT on the 3-unit
smoke, so it fires in both directions.

**First 3 of 36 n26 matrices** (roster = 24 FTs + π0 + π0.5):

| matrix | k=8 | k=32 | k=128 |
|---|---|---|---|
| `layers.0.self_attn.k_proj` | z −185.1 | z −291.0 | z −552.8 |
| `layers.0.self_attn.q_proj` | z −488.5 | z −809.3 | z −1430.2 |
| `layers.1.self_attn.k_proj` | z −136.8 | z −188.9 | z −329.5 |

All `BEYOND_NULL_below`.

**PREDICTION, recorded now with 33 of 36 matrices still uncomputed**, so that it is a prediction
rather than a description: **H_core-survives will be SUPPORTED** — the 26-unit consensus will read
`BEYOND_NULL_below` on a large majority of the 36 q/k matrices (I predict ≥ 30/36 at k=8), and the
frozen §6 rule ("survives iff the 26-unit consensus beats the matched-rotation null band") will
return SURVIVES. The universally-untouched q/k core over the 24 PG1 fine-tunes will NOT be broken by
the VLA writes.

**What would falsify it, and I am watching for it:** the three matrices so far are all early layers
(0 and 1). The core could be a property of early attention and collapse in the mid/late stack, which
is exactly where the lineage's other mid-stack findings live. Lexical key order puts layers 0, 1,
10–17 before 2–9, so the deep layers arrive next and the early-layer-only failure mode would show up
there. If ≥ 7/36 come back AT_NULL I will report the prediction as missed, and by layer.

**Caveat that stands regardless of the count:** this is the CORE test only. `H_hop-disjoint` is a
separate row and, under A12, now requires clearing the unrelated-FT reference as well as Haar — the
smoke said every cross-hop overlap fails that second null. The two Arm S rows may well land in
opposite directions, and nothing about a surviving core implies anything about shared write channels.

---

## 2026-08-01 — budget sweep COMPLETE: SEPARABLE-WITH-BUDGET. The mechanism is dictionary collapse.

| steps | lr | emergent | fvu_after | n_live |
|---|---|---|---|---|
| 4000 | 1e-4 (A9 default) | 0.0002 | 0.0623 | **32768 (100%)** |
| 20000 | 1e-4 | 0.0002 | 0.0530 | **32768 (100%)** |
| 4000 | 1e-3 | 0.0398 | 0.0758 | 1531 |
| 20000 | 1e-3 | **0.0679** | 0.0758 | **943** |

Bar = planted/2 = 0.0556. The last setting clears it. **Verdict: SEPARABLE-WITH-BUDGET.**

**`n_live` is the diagnostic I had not been reading, and it explains everything.** At lr 1e-4 EVERY
one of 32768 latents counts as live. That is not a healthy sparse dictionary — it is one that
reconstructs by smearing signal across every latent, which is precisely why every decoder norm lands
at r ≈ 0.5 and the relative-norm classifier has nothing to separate. At lr 1e-3 / 20k steps the
dictionary converges to 943 live latents against 576 true atoms — the right order of magnitude — and
recovers 0.0679 of a planted 0.1111.

So the earlier readings were all symptoms of one cause: FVU looked fine (0.05–0.08) throughout
because a smeared dictionary still reconstructs; only `n_live` and the r-histogram exposed it. **FVU
health is not dictionary health**, which is a sharper version of the PLENUM lesson already on the
books ("FVU health ≠ identity").

**Amendment A14 written** — Arm X trains at 20000/1e-3, superseding A9's port-inherited defaults.
Required and visible, because A9 froze those values and this changes them after seeing a preflight.

**The W4 question now has a cheap second diagnostic.** Beyond `rel_norm_hist`, W4's banked stats
should carry `n_live`. If W4 at `CC_LR = 1e-4` also reports ~100% of its dictionary live, its
dictionary was in the same degenerate regime and "no new features" is what that regime reports
regardless of truth. If its `n_live` is a small fraction, it converged properly on real data and only
this synthetic plant is fragile at that lr. Two numbers, one read, and it settles. Still unasserted.

---

## 2026-08-01 — P1 PASSES at the A14 setting. §0 COMPLETE. TESSERA IS FROZEN.

| arm | emergent | n_live | fvu_after |
|---|---|---|---|
| planted | **0.0679** | 943 | 0.0758 |
| negative control (identical sides) | **0.0000** | 882 | 0.0822 |

Frozen rule: recovered ∈ [0.0556, 0.2222] AND fvu_after < 0.5 AND beats the negative control.
All three hold. **P1 = PASS.**

**The negative control is what makes this a pass rather than a coincidence.** It converged to a
HEALTHY dictionary — 882 live latents, comparable to the planted arm's 943, not the degenerate
32768 — and still reported exactly 0.0000 emergent. So the reading is not "no emergent because the
dictionary collapsed"; it is "no emergent because there is none." An instrument that manufactured
emergent features at the higher learning rate would have failed right here, which is precisely the
risk the two-sided bracket and the identical-sides control were written to catch.

**§0 freeze-blocking checklist is COMPLETE:**
  1. U3 residual — CLOSED, verdict CONSTRUCTION (the map's u3 is the pre-training artifact).
  2. Crosscoder port preflight P1 — GREEN at the A14 setting.

**FREEZE.** spec sha256 `1175239ae78afce74f60960781e7ee61062e87e9c0255583de943fc16d2856e7`, UTC `2026-08-01T20:02:46Z`, branch `science/tessera` from `main` @ `47a299b`.
Amendments A1–A14 are pre-freeze and are part of the frozen contract. Everything after this point
runs under it: no threshold moves, no rule is reinterpreted post-unblind, and any further change is
a labelled post-freeze exploratory amendment with no confirmatory weight.

Arm S was launched BEFORE this freeze and is mid-flight. That is disclosed rather than hidden: its
two tests (H_core-survives, H_hop-disjoint) were fully specified in the spec and in A12 before it
started, its P-S1 control passed 108/108, and the H_core-survives prediction was recorded at 3/36
with 33 matrices uncomputed. No rule governing it changed while it ran.

---

## 2026-08-01 — execution begins; three post-freeze defects, all in wiring rather than science

Five arms dispatched: Arm S (CPU), Arm X, and the three K1 faculty bank sweeps. Three defects
surfaced in the first hour of real execution, none of them in an estimand and all of them capable
of producing a plausible artifact:

1. **Arm X still wired to the superseded A9 training setting.** The freeze recorded A14
   (20000/1e-3); the CODE still called `train_crosscoder` with the port defaults (4000/1e-4) — the
   exact setting P1 had just proven cannot recover a planted 0.1111 emergent fraction. Left alone
   it returns emergent ≈ 0 on every lineage pair, which IS the boundary theory's predicted answer,
   delivered with a passing identity band and a clean shuffle null. **A freeze records an
   amendment; it does not propagate it.** Caught by reading the code against the contract.
2. **`pg1_sd` built from `model.state_dict()`** rather than `lacuna_shell.pg1_baseline_sd` — the
   `model.`-prefixed namespace means all 603 VLM keys miss their shell counterpart. Caught by
   `install_canon`'s own assert, 15 min in.
3. **`_specter_shared.build_vqa_item` derives its target with the VQAv2-specific
   `majority_answer`** (a list of `{"answer": str}`). TextVQA gives plain strings and COCO-captions
   gives references, so K1's `ocr` and `caption` sweeps both died inside the Σ harvest with
   "string indices must be integers". `task` was already in scope and every TaskSpec exposes
   `refs_fn` — it simply was not used. Fixed in the shared module with the VQAv2 branch kept
   byte-identical so existing SPECTER/CARRY numbers reproduce.

**And one that was mine and procedural.** I left an orphaned `nohup` retry loop running after
switching to a Monitor, and both fired: two Arm X instances briefly wrote to the SAME s3 prefix.
Killed within minutes, but two writers on one prefix produce an artifact that looks complete and is
interleaved. **One retry mechanism per job, always** — the redundancy was the hazard, not the
insurance.

**Arm S n26 so far: 45/45 `BEYOND_NULL_below`**, layers 0, 1, 10–15. The prediction recorded at
3/36 is tracking, and the named falsifier (a core confined to early attention) has now been tested
against six mid-stack layers without firing. 21 matrices remain, including layers 2–9.

---

## 2026-08-01 — the three faculty curvature bases DISCRIMINATE (K1's design premise, checked)

First layers from all three K1 bank sweeps, after the target-schema fix:

| faculty | L0 k_stiff | L1 k_stiff | spikes | fidelity |
|---|---|---|---|---|
| vqa | 902 | 896 | 0 | ~1e-15 |
| ocr | **308** | **608** | **1** | ~2e-15 |
| caption | 882 | 864 | 0 | ~1e-15 |

**This is the check K1 rests on and I had not yet made.** `footprint(u, f)` is only capable of
explaining a per-(unit, faculty) outcome if the faculty bases actually differ; if the three came
back near-identical the footprint would be a per-UNIT constant and K1 could not test its hypothesis
even in principle — it would be structurally unable to fail in an informative direction. OCR's
stiff dimension at L0 is a third of vqa's and it finds a stable spike where the other two find
none, so the bases are genuinely faculty-specific. This is the same discrimination gate
`quorum_arm0` applies to its energy-vs-susceptibility bases before spending GPU on a contrast.

It also retroactively justifies building these banks at all rather than reusing QUORUM's single
global dc/ppl operator, which was the stated reason for the job (§2 K1 instrument) but had until
now been an argument rather than a measurement.

**Materialization fidelity ~1e-15 against a 1e-8 assertion on all three** — the leg that genuinely
certifies these operators. `fd ≈ 1.0` remains the known-uninformative bf16 finite difference,
reported and not gated per A13.

**Caveat carried forward:** `spikes = 0` at most layers for vqa and caption means Q is essentially
bulk-only there — the operator has no stable spike structure at n_op = 16. That is a real property
of the measurement to disclose in the result, not a defect, but it bounds how much of the curvature
subspace is spike-driven versus band-completion-driven, and the footprint inherits that.

---

## 2026-08-01 — vqa bank COMPLETE, and a scope caveat on K1 that must be in the result

`tessera_k1_banks_vqa`: 18/18 layers, `faculty_certified = True`, max fidelity error **1.35e-15**
against a 1e-8 assertion, `base_ppl = 22.42582860877315` digit-exact (P5), sha256 `07cc0736f2ee6597`.
k_stiff spans 810–982 (median 898).

**`n_spikes = 0` at every one of the 18 layers.** Stated plainly because it bounds K1:

The Q operator is built from stable spikes PLUS band completion. With no spikes at any layer,
vqa's curvature subspace is **entirely band-completion-driven** — it carries no directly-measured
spike structure. Materialization fidelity certifies that the dense Q matches its own closed form;
it does NOT certify that the operator found real curvature spikes. Those are different claims and
only the first is established for vqa.

Consequences, flagged now rather than at unblinding:

1. **The footprint inherits it.** `footprint(u, f)` projects onto the top-679 directions of a Q
   that is bulk-only for vqa. Whether that is "the faculty's curvature subspace" in the sense
   QUORUM validated is a live question — QUORUM's banks came from a dc/ppl operator that DID find
   spikes, so K1 may not be testing the same object it inherited the ρ=0.654 result from.
2. **Probably an n_op artifact, and testable.** At `--n-op 16` (A1=8, A2=8) `stable_spikes`
   requires agreement across two 8-item halves plus a held-out Rayleigh check. OCR found a spike at
   the SAME item count (L0, L1), so the recipe can fire — it did not for vqa. A higher n_op would
   settle whether vqa genuinely has no spike structure or the estimate is starved.

**Nothing is being relaxed post-freeze.** The bank stands as measured and K1 runs on it. This is a
disclosed scope caveat on what K1's footprint is computed over, and it goes into the result doc in
these words. If K1 lands null, "the curvature subspace was bulk-only for 1 of 3 faculties" is part
of why, and a reader must be able to see that without digging.

---

## 2026-08-01 — Arm X identity calibration: the SHUFFLE null is the binding reference, not the band

Identity pair (PG1, PG1), L9 seed 0, at the A14 setting:

| pairing | emergent | n_live | fvu_after |
|---|---|---|---|
| true (row-aligned, both passes hash `7cbf1c39da63809a`) | **0.0000** | 8920 | 0.013 |
| shuffled (pairing destroyed, N4 null) | **0.1871** | — | — |

**The sensitivity leg holds on real activations.** The instrument manufactures 18.7% emergent from
a broken pairing and exactly 0% from a true one, so the identity pair's zero is a real absence, not
a blind classifier. P1 established this synthetically; it now holds on PG1's own activations, and
the A14 setting produces a healthy 27%-live dictionary at FVU 0.013.

**The consequence that matters, and it tightens Arm X rather than loosening it.** The shuffle null
(0.1871) is HIGHER than P1's planted ground truth (0.1111). So an emergent fraction anywhere in the
0.1–0.2 range on a real lineage pair sits at or below what UNCORRELATED streams manufacture. The
binding reference for the π0 / π0.5 fractions is therefore the shuffle null, not only the
identity band, and the bar for any "features erased" reading is correspondingly higher than §6 X's
identity-band rule alone implies.

This is not a post-freeze rule change: §6 X labels fractions against the identity band, and the
shuffle null was already specified as N4 in the port and computed per seed. What changed is my
understanding of WHICH null binds, and the honest move is to report both against every pair and let
the stricter one govern the language — which the frozen scope-cap wording for π0 ("features
unmeasurable through this forward", never "erased") already anticipates.

It also retroactively justifies the harvest hash assert: at a 0.187 shuffle null, a subtly
mispaired stream would present as a major feature-emergence finding rather than as an error.

---

## 2026-08-01 — K1 POWER WARNING, recorded before the fit returns a number

First footprint out of the MDE, `ft-ai2d` at the registered rank 679:

| faculty | footprint | chance floor r/d |
|---|---|---|
| vqa | 0.3608 | 0.3315 |
| ocr | 0.3647 | 0.3315 |
| caption | 0.3623 | 0.3315 |

**The three faculty footprints differ by 0.004 while sitting ~0.03 above the floor.** Between-faculty
variation is roughly 13% of the above-floor signal.

**Why this bears on whether K1 can answer its question at all.** `footprint(u, f)` is added to a fit
whose outcome varies per (unit, faculty). If the footprint is nearly constant ACROSS faculties within
a unit, it is effectively a per-UNIT predictor, and it can only explain between-unit variance — not
the per-faculty pattern PLENUM's other three predictors also failed to explain. A null ΔLOO would
then be substantially uninformative about the curvature hypothesis: it would report that a
near-constant column adds nothing, which is closer to arithmetic than to evidence.

**This is NOT the discrimination check passing and then failing.** The BANKS discriminate — ocr's
k_stiff runs 308 where vqa's runs 810. What this shows is that discrimination in the stiff dimension
does not survive into the top-679 projection: the three faculties' rank-679 subspaces evidently
overlap heavily, so the energy-weighted write fraction comes out nearly the same. Those are
different properties and I conflated them when I recorded the earlier "the bases discriminate" entry.
That entry stands as written about k_stiff; it did not license the inference I drew from it.

**Recorded now, with 23 of 24 units still uncomputed and no fit run.** After the fit this reads as an
excuse; before it, it is a power caveat with a number attached. If K1 lands null, the result doc must
say the predictor had little faculty-specific range on this population — and must quote the 0.004
spread against the 0.03 excess.

**What could still rescue the arm:** the spread may widen across units. ft-ai2d is one FT and its
write may simply be diffuse. If some units show large between-faculty footprint differences, the
column carries real per-(unit,faculty) signal after all. That is checkable in the same artifact —
`footprints` holds all 24 × 3 — and it is the first thing to look at when the job lands, BEFORE
reading ΔLOO.

---

## 2026-08-01 — ARM S COMPLETE. Both rows land, in opposite directions.

`tessera_s_full2`, exit 0, `smoke=false`, label "CONFIRMATORY — the registered Arm S test".

### Row 6 — H_core-survives: **SUPPORTED**

`P_S1_control`: **PASS**. 36/36 q/k matrices `BEYOND_NULL_below` on the 24-unit control roster,
**36/36 on the 26-unit roster**, at every k in {8, 32, 128} — 108/108 n26 cells, zero AT_NULL, zero
ABOVE_NULL, all 18 layers.

**The q/k input subspace that all 24 PG1 fine-tunes jointly leave untouched remains jointly
untouched when π0 and π0.5 join the consensus.** The VLA hops rewrite the model into a robot policy
and destroy its multimodal behaviour, and they still do not write into the directions the task
fine-tunes also avoid.

Prediction recorded at 3/36 (≥30/36 at k=8): **met at 36/36**. Its named falsifier — a core confined
to early attention, with layers 2–9 arriving last under lexical key order — is dead: every layer
reads beyond null.

### Row 7 — H_hop-disjoint: the second null carried the verdict

| pair | n | median overlap | CI | SHARED | ENERGY-ALIGNED | anti |
|---|---|---|---|---|---|---|
| install~pi0 | 126 | 0.06436 | [0.05630, 0.07380] | **0** | 126 | 0 |
| install~pi05 | 126 | 0.05544 | [0.05157, 0.06117] | **0** | 126 | 0 |
| pi0~pi05 | 126 | 0.04743 | [0.04419, 0.05451] | **0** | 125 | 1 |
| install~ft24 | 108 | 0.14750 | [0.13013, 0.17153] | 6 | 102 | 0 |
| pi0~ft24 | 108 | 0.08401 | [0.07737, 0.10089] | **0** | 108 | 0 |
| pi05~ft24 | 108 | 0.06216 | [0.05793, 0.07231] | **0** | 107 | 1 |

Every median exceeds the Haar p97.5 of 0.0325. **Against Haar alone, all 702 cells read
SHARED-CHANNEL — a lineage-wide shared write channel across install, π0, π0.5 and the FT family.**
Against A12's unrelated-FT reference, **694 of 702 read ENERGY-ALIGNED**: the overlap is what any two
large writes on these models produce. Only 6 cells (install~ft24) clear both nulls.

**A12 flipped 99% of this row.** It was added after the layer-0 smoke showed cross-hop overlaps 4–5×
above Haar while two UNRELATED fine-tunes overlapped each other just as much — and it was registered
and implemented before any full-scale overlap number existed. Without it Arm S would have reported a
novel, unifying, and false structural finding, with a tight CI and a null it beat by 2–4×.

The Haar null is arithmetically correct — its drawn mean matches the analytic r/n to four decimals,
checked in the offline gate. It was still the wrong null for this question. **A verified null is not
a sufficient null.**

### What Arm S does and does not establish

It establishes a surviving invariant core. It does NOT establish that the lineage's writes share a
channel — that reading survives only against a null blind to the energy-location of writes, which
CLEAVE and QUORUM had already documented. The two rows are independent and they landed opposite,
which is why they were registered as separate hypotheses rather than one narrative.

---

## 2026-08-01 — K1 footprint range, restated (and a framing correction)

With 7 units instead of 3, the footprint's faculty-specific range is larger than the first three
units showed:

| statistic | value |
|---|---|
| between-**unit** sd of mean footprint | 0.01530 |
| within-unit between-**faculty** spread, mean | 0.00647 |
| within-unit between-faculty spread, max | 0.01600 (`ft-cococap`) |

Between-faculty variation is **~42% of between-unit variation**, not the ~2–13% the first three
units implied. The registered rescue condition appeared: `ft-cococap` 0.0160, `ft-docvqa` 0.0101,
`ft-gqa` 0.0090, against `ft-aokvqa-mc`'s 0.0007. The footprint is heteroscedastic across units —
some writes are diffuse across faculties, others markedly are not — and it does carry
per-(unit, faculty) signal.

The earlier entry drew its reading from the three tightest units in the roster. "Near-constant
across faculties, effectively a per-UNIT predictor" was too strong. The power caveat stands in
weakened form — a mean spread of 0.0065 is small in absolute terms and K1's sensitivity is
correspondingly limited — but the arm is not structurally unable to answer.

**Framing correction, and it is the more important half.** I called the confound-hunt "the
pessimistic reading" and its update "the favorable direction." Both are wrong frames. Pessimism
belongs on the INSTRUMENT — confounds, bugs, mistakes, inaccuracies — and nowhere else. A result has
no favorable direction; it is truth, and every real measurement is progress. Flagging what weakens a
result quickly while flagging what strengthens it slowly is itself a bias, and I was doing exactly
that. Same standard both ways.

---

## 2026-08-02 — arithmetic correction to the Arm S row-7 totals, caught by the figure

I reported the cross-hop tally as "648 of 654 ENERGY-ALIGNED". **The correct totals are 694
ENERGY-ALIGNED, 6 SHARED-CHANNEL, 2 ANTI-ALIGNED, over 702 cells** (126×3 hop–hop + 108×3 hop–FT).
I mis-summed the per-pair counts and repeated the wrong figure. The verdict is unchanged — 98.9% of
cells sit inside the unrelated-FT reference either way — but the numbers in the result doc must be
the artifact's, and these are now.

Caught by rendering F7, which computes its own totals from `per_key`. That is an argument for
generating figures from the artifact rather than transcribing summary numbers into them: the figure
disagreed with my prose and the figure was right.

**Figures rendered** (`tessera_figures.py`, PNG + PDF, provenance footer on each): F2 the 26-unit
consensus against its matched-rotation band; F7 the COMPLETE cross-hop sweep — every pair × every
matrix against BOTH nulls, per the house complete-sweep rule; F3/F4/F5 render explicit PENDING
placeholders until K1, Arm X and K3 land, rather than being omitted.

F7 shows the row-7 result directly: every colored point clears the dashed Haar line, and almost
every one sits below the gray per-matrix unrelated-FT reference. The gray reference also varies
enormously matrix to matrix (0.15–0.57), which is itself worth seeing — a single pooled FT-reference
number would have been the wrong control shape.

---

## 2026-08-02 — Arm X, PG1 → π0 at L9: no new features, ~2% of PG1's features LOST

| | π0 s0 | π0 s1 | identity control | π0's own shuffle null |
|---|---|---|---|---|
| emergent (after-only) | 0.0000 | 0.0000 | 0.0000 (4/4 cells) | 0.0283 / 0.0309 |
| **LOST (before-only)** | **0.0199** | **0.0234** | **0.0000** | — |
| counts | 11061 shared · 0 emergent · **225 lost** | 11047 · 0 · **265** | 8920 · 0 · 0 | — |
| n_live / fvu | 11286 / 0.0061 | 11312 / 0.0060 | 8920 / 0.0130 | — |

**π0 adds no features the crosscoder can attribute to it alone, and ~2% of PG1's features are no
longer driven on the π0 side. 97.9% remain shared.**

Three things make the 2% load-bearing rather than suggestive:
1. the identity control returns LOST = 0.0000 EXACTLY on both seeds and both sites, so a 2% lost
   fraction is not what this instrument manufactures on a model against itself;
2. it reproduces across independently-initialised dictionaries (225 vs 265 latents);
3. emergent is exactly zero against π0's OWN shuffle null of ~0.03, so the asymmetry is real —
   features go missing, none appear.

At feature grain and at this site, **π0's behavioural floor is not explained by erasure of PG1's
multimodal features**: roughly 98% remain drivable in π0's residual stream. That is the
present-but-unread shape. Scope, held deliberately: L9 ONLY (L14 is still training and behaves very
differently — sparser dictionary, 8× larger shuffle null), one pair, and §7's SAP pools sites only
on sign agreement. The π0 verdict is stated when L14 lands, not before.

Also banked for free: X-d's identity control reproduced X-c's numbers BIT-IDENTICALLY nine hours
later on a different instance (n_live 8920, fvu 0.0130, emergent 0.0000).

## 2026-08-02 — K3's P3 control fired, and the plant was the problem

P3 VOIDed at scale = 1.0: `gain_full = -0.0067` against `MIN_GAIN_FULL = 0.08`. **The control worked
— the PLANT did not.** A rank-1 that moves the readout by 0.7% is invisible to it, so the sweep never
ran and n* came back None.

That is not "the readout cannot resolve compact storage"; it is "nothing was asked of the readout".
Same failure shape as P1's noise leg, and the same remedy: give the control dynamic range. P3 now
walks scales 1 → 256 until |gain_full| clears MIN_GAIN_FULL, then requires n* ≤ 2 uncensored AT THAT
SCALE. The acceptance threshold is untouched; if no scale is visible the verdict is
**VOID-READOUT-NO-RANGE** and every attempt is recorded.

**Prior defect on the record:** the first version of P3 only LOGGED the injection and never swept it
— a gate that could not fail, inside the job whose purpose is to prevent exactly that. K3's entire
n* claim rests on this control, so it is the worst place in the program to have put one.

---

## 2026-08-02 — K1, THE MDE: H_nothing-still, and N3 fired

**Footprint range first, as pre-committed** (read BEFORE ΔLOO, 24 units, rank 679, floor 0.33154):

| statistic | value |
|---|---|
| between-UNIT sd of mean footprint | 0.01143 |
| within-unit between-FACULTY spread, mean | 0.00962 (max 0.02201, min 0.00070) |
| **faculty variation / unit variation** | **84.1%** |

All three faculties certified, `void_faculties: []`. **My early power concern was wrong by roughly
an order of magnitude** — 2–13% at 3 units, 42% at 7, **84% at 24**. I had read the three tightest
units in the roster. The predictor had ample faculty-specific range; K1 is not a power failure.

**The fit** (n=24, faculties [vqa, ocr, caption], 72 rows, the frozen PLENUM pipeline reused):

| predictor | ΔLOO | p_perm | r2_base → r2_aug |
|---|---|---|---|
| membership | −0.004340 | 0.5347 | −0.9914 → −0.9957 |
| ‖ΔW‖ | −0.859324 | 0.9505 | −0.1364 → −0.9957 |
| similarity | −0.091806 | 0.9145 | −0.9039 → −0.9957 |
| **curvature footprint** | **+0.040969** | 0.2014 | −0.9957 → −0.9547 |
| **N3 — permuted labels** | **+0.033741** | **0.0740** | — |

CI **[−0.7224, +0.1521]**, `excludes_zero = False` ⇒ frozen verdict **H_nothing-still**.

### N3 FIRED, and it governs the reading

Permuted labels produce **82% of the real ΔLOO** with a SMALLER p-value (0.074 vs 0.201). The
registered rule is "permuted labels score like real → pipeline leak, halt", and it fires.

The mechanism is visible in `r2_base = −0.9957`: the fit predicts far worse than the outcome mean,
and adding almost any column to a baseline that degenerate raises LOO-R² irrespective of the labels.
That is arithmetic on a misspecified fit, not curvature signal.

**So the +0.041 point estimate carries no information and must never be reported as a weak positive
trend.** What K1 licenses: the curvature footprint does not rescue faculty-survival prediction where
recipe membership, ‖ΔW‖ and similarity failed — its CI spans zero. What K1 does NOT license: any
directional reading of the point estimate.

**And note what this does to the "upgrade" framing.** The spec anticipated that a dead K1 would
upgrade PLENUM's null to "not even the QUORUM-validated predictor". That upgrade holds on the CI,
but it should be stated with N3 attached: on this population the ΔLOO statistic itself has no
resolving power in the positive direction, because its baseline is degenerate. A future test of the
curvature hypothesis needs a fit whose base R² is not −0.99 — that is a statement about the OUTCOME
being unpredictable by ANY of these four families, which is PLENUM's finding, arriving again from a
new direction.

---

## 2026-08-02 — K3: n*(PG1-VQA) = 580, and π0.5's arm honestly has no range

`tessera_k3g`, exit 0. ρ_break = 0.9460 (QUORUM's, from `quorum_disc`).

| arm | gain_full | n* | status |
|---|---|---|---|
| **P3 planted rank-1** | −0.1387 (scale 256) | **1.0** | **PASS — readout certified** |
| **pg1 (the install write)** | **0.544** | **579.91** | measured, uncensored |
| π0.5 | 0.0687 | — | NO RANGE: below `MIN_GAIN_FULL` 0.08 |

**Result: n*(PG1-VQA) = 580.** Removing the top-580 energy directions of the install write is what it
takes to break PG1's VQA. The readout is certified at n* = 1.0 on a planted rank-1, so it CAN
resolve compact storage and simply does not find it here: **PG1's VQA is stored redundantly, not
compactly** — the redundant end of QUORUM's own 1 → 1028 n* continuum.

**π0.5 reports no n*.** Its gain over the pre-install reference is 0.0687, just under the 0.08
threshold, so there is too little to remove and the guard refuses to produce a number. **A10's
same-n* / different-n* comparison therefore cannot be made** — "does π0.5's retained VQA ride the
directions the install created?" stays OPEN, not answered. The gap is narrow (0.0687 vs 0.0800) and
I am NOT lowering `MIN_GAIN_FULL` to capture it: that threshold is QUORUM's, calibrated on QUORUM's
readout, and moving it after seeing the number is the post-hoc adjustment the freeze exists to
prevent.

**What it took to get here — six attempts, five distinct defects, all mine:**
1. `x or y` on TENSORS (`__bool__` on a multi-element tensor);
2. Δ_install undefined on the EXTENDED embedding (257216 vs 256000 rows);
3. P3 only LOGGED its injection and never swept it — a gate that could not fail, in the job whose
   purpose is preventing exactly that;
4. **P3 fired and VOIDed** at scale 1.0 (gain −0.0067): the control worked and the PLANT was
   invisible. Fixed with a scale ladder; the acceptance threshold never moved;
5. the REFERENCE state: `reset()` leaves PG1 in the shell, so installing base + (ft − base)
   reconstructed PG1 and `gain_full ≈ 0` BY CONSTRUCTION. That reported as "the install write has no
   measurable range", which reads like a finding about the lineage and was a statement about my
   own reference.

Defect 5 is the one to remember: `MIN_GAIN_FULL` caught it and refused to emit an n*. A range guard
earns its cost exactly when a broken setup would otherwise produce a plausible number.

---

## 2026-08-02 — K2 scored 3/3, and it is much weaker evidence than that looks

`tessera_k24b`, labels from `plenum_agg_final2` (the 26-unit fit — the artifact that HAS π0/π0.5
rows; `plenum_agg_fc` excludes them, which is exactly what makes K2 out-of-family, and is also why
the first scoring pass returned VOID 0/0).

| faculty | S(π0) | S(π0.5) | predicted | observed | hit |
|---|---|---|---|---|---|
| vqa | 0.1546 | 0.4888 | π0 | π0 | ✓ |
| ocr | 0.2818 | 0.3533 | π0 | π0 | ✓ |
| caption | 0.0000 | 0.8597 | π0 | π0 | ✓ |

**3/3 — and it must NOT be read as a 1-in-8 result. Three reasons, all structural:**

1. **It is ONE call replicated three times.** π0's footprint exceeds π0.5's on every faculty
   (0.3569–0.3596 vs 0.3457–0.3492), so the direction emits the identical prediction three times.
   Effective n = 1.
2. **The answer was already public.** This spec's own §2 cites the known pattern as "π0 all-dead ·
   π0.5 faculty-split". Predicting π0 more damaged predicts what PLENUM had established. Chance is
   near 1, not 0.5.
3. **The generating sign is not established.** K1's +0.041 has a CI spanning zero and an N3 that
   fired. A prediction from an unestablished direction, scored against a known answer, cannot
   upgrade that direction.

So K2 is recorded as a HIT that carries almost no evidential weight, and the result doc must say so
in these words rather than reporting "3/3".

**K4 census** (exploratory, never in a BH family), at r=679 against floor 0.3315:

| unit | energy | susceptibility | random |
|---|---|---|---|
| π0 | 0.3933 | 0.3596 | 0.3315 |
| π0.5 | 0.3640 | 0.3481 | 0.3317 |

Both VLA writes are energy-located with a modest curvature tilt — the same shape CARRY and QUORUM
found for the FT family. The VLA hop does not write differently in this decomposition.

### The seal mechanism, corrected

The two K2 runs produced DIFFERENT seal hashes (`ea47274f…` vs `5f6182d9…`) on content I expected
to be deterministic. Byte-diff: a ONE-ULP difference, `0.3572203699263257` vs `…258` — float
non-determinism in the energy-weighted accumulation over 126 matrices. Scientifically inert; no
prediction changes.

But it means **the seal hash is not a cross-run reproducibility guarantee**, and I implied it was
when I called the seal "checkable rather than asserted". What the mechanism actually guarantees is
the WITHIN-RUN write ordering: `sealed_predictions.json` is written before any label is read. That
ordering is the real protection; the hash pins one run's content, not equality across runs.

---

## 2026-08-02 — ARM X, π0 COMPLETE (grid row 4): no new features; 92–98% of PG1's retained

`tessera_x_c`, exit 0. Identity band [0.0, 0.0] over 4 cells.

| site | emergent (s0, s1) | **LOST (s0, s1)** | π0's OWN shuffle null |
|---|---|---|---|
| L9 | 0.0000, 0.0000 | **0.0199, 0.0234** | 0.0283, 0.0309 |
| L14 | 0.0000, 0.0000 | **0.0763, 0.0728** | 0.1043, 0.1145 |
| identity (both sites) | 0.0000 ×4 | **0.0000 ×4** | 0.1804–0.2721 |

**π0 adds no features the crosscoder can attribute to it alone — zero emergent in all four cells —
and PG1's features are 92–98% retained.** LOST is non-zero and reproducible at both sites against an
identity control that returns EXACTLY zero on all four of its cells, so the loss is real rather than
manufactured. Sign agreement holds across sites (emergent 0 at both, LOST positive at both), which
is §7's condition for pooling.

**This is the present-but-unread reading, now with both sites behind it.** The overwhelming majority
of PG1's multimodal features remain drivable in π0's residual stream while π0's multimodal behaviour
sits at the floor. Whatever destroys the behaviour is not erasure of the feature store.

**Two constraints that belong in the claim, not after it:**

1. **The loss is site-dependent and larger deeper** — 2.0% at L9 vs 7.5% at L14, a 3.7× increase.
   "98% retained" understates it at L14; the honest quote is the RANGE, 92–98%.
2. **At L14 the LOST fraction (0.075) sits BELOW π0's own shuffle null (0.109)**, so at that site the
   loss is not separated from what mispairing manufactures. L9 is the cleaner cell — LOST 0.021
   against a shuffle of 0.030 — and there the identity control's exact zero is what carries it.

So the strongest defensible form: **at L9, π0 loses ~2% of PG1's features and gains none, against an
identity control that manufactures exactly zero of either.** L14 agrees in sign and direction but its
LOST does not clear its own shuffle null.

Also on record: the emergent=0 finding is the more robust half — exactly zero in 4/4 cells against
pair-specific shuffle nulls of 0.03–0.11 — while the LOST magnitude is the site-sensitive half.

---

## 2026-08-02 — ROW 3, the install hop: no new features. The W4 hypothesis I built goes the OTHER way.

`tessera_x_d`, install pair (PG1⟨gemma-2b decoder⟩ → PG1), §8 single-seed density:

| site | emergent | its OWN shuffle null | ratio |
|---|---|---|---|
| L9 | 0.0013 (6 / 4793 live) | 0.1339 | 1 : 103 |
| L14 | 0.0087 (25 / 2887 live) | 0.2342 | 1 : 27 |

**The install hop adds essentially no new features — PG2's W4 verdict REPLICATES on the Gemma-1
lineage**, measured on an instrument P1 certified as recovering 0.0679 of a planted 0.1111.

**This closes the W4 thread against my own hypothesis, and that is the useful part.** From the
`CC_LR = 1e-4` finding onward I built a careful case that W4's "no new features" might be an
artifact of a learning rate that cannot recover a planted signal — flagging it repeatedly as
unasserted, naming the two banked numbers that would settle it. The measurement went the other way:
at a setting PROVEN sensitive, the analogous install contrast still returns ~0. So "no new features"
reads as a property of install hops rather than of the training configuration.

Strict scope retained: this is the Gemma-1 lineage, not PG2's; W4's own `rel_norm_hist` and `n_live`
are still unread; and this is single-seed per the §8 cut. What changed is the DIRECTION of the
evidence, and it is opposite to what I expected.

**The asymmetry that survives is sharper than either half alone:**

| hop | emergent |
|---|---|
| install (gemma-2b decoder → PG1) | 0.0013 · 0.0087 — small but NON-ZERO at both sites |
| VLA (PG1 → π0) | 0.0000 · 0.0000 · 0.0000 · 0.0000 — EXACTLY zero in all four cells |
| identity (PG1 → PG1) | 0.0000 ×4 |

Creating the multimodal model adds a few features the crosscoder can attribute to it alone.
Converting it into a robot policy adds none — while retaining 92–98% of what was there.

---

## 2026-08-02 — π0 vs π0.5 at L9: feature loss TRACKS behavioural loss, but far too small to explain it

`tessera_x_d`, §8 single-seed density (recorded in `density_cut`, `cut_applied: true`):

| pair | behaviour | emergent | **LOST** | its own shuffle null |
|---|---|---|---|---|
| identity | — | 0.0000 | **0.0000** | 0.1871 / 0.2610 |
| install | — | 0.0013 / 0.0087 | **0.0000** | 0.1339 / 0.2342 |
| **π0** | at the FLOOR | 0.0000 | **0.0199 / 0.0234** (L9) · 0.0763 / 0.0728 (L14) | 0.028–0.115 |
| **π0.5** | RETAINS VQA | 0.0000 | **0.0000** (L9) | 0.2152 |

**A clean dissociation, and it contradicts the reading I floated one turn earlier.** I had said that
if π0.5 lost features comparably to π0, the behavioural difference would sit entirely downstream of
the store. It does not: π0 — behaviour at the floor — loses ~2% of PG1's features at L9, while π0.5
— which retains VQA — loses EXACTLY zero, indistinguishable from a model compared with itself.
There IS a feature-level correlate of the behavioural difference between the two VLA hops.

**The magnitude is what keeps this honest.** 2% feature loss against a collapse to chance is a large
mismatch: π0 still retains 98% of its features at L9. So the correct reading is NOT "erasure explains
the floor". It is that a real but MINOR erasure component distinguishes π0 from π0.5, and it is far
too small to account for the behavioural gap on its own. **Present-but-unread survives as the
dominant account**, now with a measured minority erasure term that π0.5 lacks entirely.

**Creation is purely additive.** The install hop LOSES nothing at either site (0.0000, 0.0000) while
adding a little (0.0013, 0.0087). Nothing of gemma-2b's feature set stops being driven when PG1 is
built; the VLA hop is the only place in this lineage where features stop being driven at all.

---

## 2026-08-02 — the F5 figure bounds K3's precision: n* = 580 is a smoothed crossing of a ±8% curve

Plotting every swept point (house complete-sweep rule) exposed what the scalar hid. Raw pg1
retention against ρ_break = 0.9460:

| rank | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 150 | 350 | 679 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| retention | 0.996 | **0.941** | 1.006 | 0.947 | 0.973 | 0.968 | 0.990 | **1.070** | **1.082** | 0.924 | 0.711 | 0.145 | 0.000 |

1. **The RAW curve dips below ρ_break once, at rank 2** (0.9412 vs 0.9460 — margin 0.005).
   Unsmoothed, n* would read 2, i.e. "compact", the opposite verdict.
2. **Retention EXCEEDS 1.0 at ranks 150 and 350** (1.070, 1.082): removing 350 directions IMPROVED
   the VQA gain by 8%. The curve's noise band is therefore ~±8%, which dwarfs the rank-2 dip by 16×.
   The isotonic smoothing (QUORUM's frozen default, `smooth=True`) is doing exactly its job —
   refusing to let one 0.5% wobble set n*.
3. **The decisive collapse is spread over 350 → 1536**, not a sharp crossing.

**Result 7 stands as REDUNDANT** — the capability survives removal of ~350 directions essentially
intact, which is the opposite end of QUORUM's continuum from compact. **But "580" must not be quoted
to three significant figures.** The defensible statement: n* is in the high hundreds, obtained as a
smoothed crossing of a curve whose noise band is ±8%.

Note also `removed_energy_fraction`: at rank 350 fully 20% of the write's energy is removed with NO
loss of VQA gain (retention 1.08). At rank 679, 37% removed and retention 0.92. That is a strong
form of the redundancy claim, independent of where exactly the smoothed curve crosses.

**This is what the complete-sweep rule buys.** A summary table reporting "n* = 579.91" would have
carried three significant figures of false precision, and nothing in the scalar would have revealed
a curve that goes ABOVE 1.0 or dips below threshold at rank 2. The figure made both visible.

---

## 2026-08-02 — the FT reference lands: π0 is the ONLY unit in the lineage that loses features

`tessera_x_d`, ft-max = `ft-aokvqa-da` (max mean survival per `plenum_agg_fc`, selected
mechanically from banked labels before any harvest):

| unit | what it is | emergent @ L9 | **LOST @ L9** |
|---|---|---|---|
| identity (PG1→PG1) | the control | 0.0000 | **0.0000** |
| install (gemma-2b dec → PG1) | creation hop | 0.0013 | **0.0000** |
| **ft-max** (`ft-aokvqa-da`) | a task fine-tune | 0.0000 | **0.0000** |
| π0.5 | VLA hop, RETAINS VQA | 0.0000 | **0.0000** |
| **π0** | VLA hop, behaviour at the FLOOR | 0.0000 | **0.0199 / 0.0234** |

**π0 is the only unit measured in this lineage that loses features at all.** Not the creation hop,
not a task fine-tune, not the sibling VLA policy that retains VQA. Every other pair returns LOST
exactly 0.0000 against pair-specific shuffle nulls of 0.13–0.27.

That is what makes π0's 2–8% interpretable rather than incidental: it is not a generic property of
adapting this model, and it attaches to precisely the one unit whose multimodal behaviour collapsed.

**The magnitude caveat still governs the claim.** 2% loss (L9) against a collapse to chance is a
large mismatch, and π0 still retains 98% of its features there. Erasure does NOT explain the floor.
What the FT reference adds is that the small loss is real and specific, not noise and not typical.

**Three signatures, now each with a within-family control:**
- CREATION adds a little (0.0013 / 0.0087) and subtracts nothing.
- ADAPTATION that preserves behaviour (ft-max, π0.5) adds nothing and subtracts nothing.
- ADAPTATION that destroys behaviour (π0) subtracts 2–8% and adds nothing.

---

## 2026-08-02 — a provenance defect in Arm X's own record, and a free cross-instance replication

Two things surfaced while building the merge step (`tessera_x_merge.py`), one a defect and one a
result. Both are recorded here before the aggregate runs.

### The defect: the artifact under-reported its own training setting

`tessera_x.py` v1 wrote `XC.CC_TRAIN_STEPS` (the A9 port constant, **4000**) into
`hyperparams.steps`, and recorded no `lr` at all — while the trainer was being given
`steps_override=a.steps` / `lr_override=a.lr`, whose defaults are A14's **20000 / 1e-3**
(`tessera_x.py:160-161, 288, 298`). Every banked Arm X artifact therefore says `steps: 4000`.

This is the single worst direction such a bug can point. A14 exists *because* P1 showed the
crosscoder cannot recover a planted 11% emergent fraction at the 4000/1e-4 setting. A reader
auditing `hyperparams` would conclude Arm X ran on the instrument P1 proved blind — and would
discard the entire arm, correctly, on the artifact's own evidence.

**The measurement is unaffected; only the record was wrong.** The override reaches
`train_crosscoder`. Verified three ways, none of them the artifact:

1. **The trainer's own progress bar** in `tessera_x_c/job.log`: `320032` lines matching `/20000 [`,
   and zero matching `/4000 [`. `tessera_x_d/job.log` opens `0/20000 [00:00<?, ?it/s]`.
2. **The launch command**, decoded from the instance's EC2 user-data
   (`i-0846e46c265c571f0`): `--agg-fc … --pairs identity,install,pi05,ft-max,ft-min --n-items 1400
   --seeds 0`. No `--steps`, no `--lr` → argparse defaults → 20000 / 1e-3.
3. **The dictionaries themselves.** P1 established that the 4000/1e-4 setting yields a degenerate
   dictionary: 32768/32768 latents live, every decoder norm at r ≈ 0.5. Arm X's cells report
   `n_live` of 8920, 4174, 3106 — converged and sparse. The A9 signature is absent everywhere.

Fixed in `tessera_x.py` (records `a.steps`/`a.lr`, and keeps the port defaults beside them so the
supersession is visible in the artifact rather than only in the spec). The banked artifacts cannot
be rewritten, so the merge carries a `hyperparams_correction` block holding **both** values plus the
evidence above. Nothing is overwritten.

*What this cost and what it did not.* It cost nothing in measurement and would have cost the whole
arm in credibility. It is the fourth time in TESSERA that a number was right and its label was
wrong — the u3 `rel_frob`, the f_perp-style category error in row 7, the K3 reference state, and now
this. **Labels rot faster than numbers.** Read the label against an independent artifact every time.

### The result: the crosscoder is bit-reproducible across instances

`identity` was measured twice — once in `tessera_x_c` (2 seeds) and once in `tessera_x_d` (1 seed),
on two different EC2 instances, days apart. The merge compares every shared (pair, site, seed)
rather than picking one:

| cell | field | `x_c` | `x_d` | equal |
|---|---|---|---|---|
| identity L9 s0 | emergent_fraction | 0.0 | 0.0 | ✓ |
| identity L9 s0 | lost_fraction | 0.0 | 0.0 | ✓ |
| identity L9 s0 | **n_live** | **8920** | **8920** | ✓ |
| identity L14 s0 | emergent_fraction | 0.0 | 0.0 | ✓ |
| identity L14 s0 | lost_fraction | 0.0 | 0.0 | ✓ |
| identity L14 s0 | **n_live** | **3106** | **3106** | ✓ |

**6/6 comparisons equal, max_abs_diff = 0.0.** Twenty thousand Adam steps on two separate L40S
instances converge to the *same live-latent count*, not merely the same fractions. The seed pinning
controls the measurement end to end, so a fraction of exactly 0.0000 is a property of the pair and
not of a lucky initialisation.

This was not designed — it fell out of re-running `identity` under the density cut. It is the
strongest determinism evidence Arm X has, and it was free.

*Recorded before the final cell (ft-min L14) lands and before the aggregate runs.*

---

## 2026-08-02 — the LOST fraction had no null. Recovering it (`tessera_x_lostnull`)

Found while auditing the Arm X cell schema, before the aggregate: `lost_verdict` is `null` in every
banked cell, and `shuffle_null` records exactly one field.

`tessera_x.py:308-309` (v1):

```python
fr_s = XC.pair_fractions(ae_s, ab, aa, device)          # computes emergent, lost, survival, dead
shuf_out.append({"seed": seed, "emergent_fraction": fr_s["emergent_fraction"]})   # keeps one
```

The shuffle-paired crosscoder was trained — 20000 steps, the expensive part — its full fractions
computed, and `lost_fraction` thrown away at the moment of storage.

**This is the null for the only non-zero number Arm X produces.** Every headline in this arm rests
on π0's LOST of 0.0217 (L9) / 0.0745 (L14) standing apart from six units at exactly 0.0000. The
zeros need no null — a non-negative null cannot be exceeded by zero. π0's number does, and it is
the one that did not have one. `emergent_fraction`, which came back 0.0000 nearly everywhere and
therefore needed a null least, is the one that got it.

*Why this survived the offline gate.* The gate's 20 checks test the pure logic — classification,
fraction arithmetic, the shuffle transform. Storing a subset of a correct dict is not a logic error;
the code computes the right thing and writes down part of it. No weight-free check of a transform
can catch a field that is simply never persisted. **The gate proves the instrument; it does not
prove the artifact schema.** Adding a "every quantity a claim rests on has a null in the same cell"
check to the offline gate would have caught it, and nothing else here would have.

**Response, launched this turn** (`i-0476aa13706e129f3`, `results/tessera_x_lostnull`,
`--pairs identity,pi0 --sites 9,14 --seeds 0 --shuffle-only`, 4 shuffle trainings ≈ 3.5 GPU-h):

- **π0 @ L9, L14** — the cells the claim rests on.
- **identity @ L9, L14** — the reference: does shuffled pairing manufacture LOST *at all* on two
  copies of the same model? Identity's real LOST is 0.0000 at 4/4 seeds, so any shuffle-LOST it
  shows is pure instrument.

The other four pairs are not re-run: their measured LOST is exactly 0.0000, and no null can make
zero smaller.

**Reporting rule, fixed now, before the numbers exist.** The frozen §11 gate is on
`emergent_fraction`; that stands unchanged. The LOST comparison is a **repair of a banked-null gap**
and is reported DESCRIPTIVELY — measured, null, and their ratio — with **no threshold invented after
the fact**. If π0's LOST lands inside the shuffle-LOST null, that is the finding and it will be
stated in the same plain register as the alternative: the 2–8% would then be what shuffled pairing
manufactures, and Arm X's honest read would become *no unit in this lineage measurably loses
features*. Both readings are written down here while both are still live.

`tessera_x.py` now stores the whole `fr_s`. `--shuffle-only` cells carry no `seeds` key, so the merge
cannot mistake a null-only run for a measured one; the merge attaches them under
`shuffle_null_full` and never overwrites banked values.

---

## 2026-08-02 — the magnitudes behind the counts (`tessera_derived.py`)

Three TESSERA rows report a COUNT: 36/36 (core survives), 3/3 (K2 seal), 694/702 (energy-aligned).
Counts are the cheap part of each of those tests. Recomputed the magnitudes from the banked
artifacts — descriptive only, no verdict changes, no threshold introduced.

### D1 — the core: how much did the VLA units actually write into it?

Adding two units to a per-unit-Frobenius-normalised consensus (`tessera_core.py:199`,
`G += AᵀA/‖A‖²_F`) **always** raises the bottom eigenvalues; the question is by how much versus what
two matched-RANDOM units of the same energy would add. Both quantities are already in the artifact.

| quantity (bottom-8, k=8, 36 q/k matrices) | value |
|---|---|
| real / null-mean, 24-unit roster | median **0.2406** |
| real / null-mean, 26-unit roster | median **0.2887** |
| bottom-8 increase from adding π0 + π0.5 | median 1.301e-04 |
| bottom-8 increase from adding 2 matched-random units | median 2.870e-04 |
| **VLA increase ÷ random increase** | **median 0.388** (range 0.008–0.788, **36/36 below 1.0**) |

**π0 and π0.5 put ~39% as much energy into the consensus-core directions as random writes of the
same Frobenius norm would, and never more than 79% on any matrix.** That is a quantitative
avoidance statement. "36/36 survives" only says the real value cleared a null whose relative std is
**0.00332** — three tenths of a percent — where the median z is **−268.6**. At that band width,
|z| ≥ 3 is cleared by any systematic structure at all, so the count was never the informative
number. The ratio is.

*This strengthens Result 3 and simultaneously deflates its headline count.* Both go in.

### D2 — K2's 3/3 is one test, not three

| faculty | footprint π0 | footprint π0.5 | Δ | S(π0) | S(π0.5) | Δ |
|---|---|---|---|---|---|---|
| vqa | 0.3572 | 0.3457 | **+0.0115** | 0.1546 | 0.4888 | **−0.3342** |
| ocr | 0.3569 | 0.3492 | **+0.0077** | 0.2818 | 0.3533 | **−0.0716** |
| caption | 0.3596 | 0.3481 | **+0.0115** | 0.0000 | 0.8597 | **−0.8597** |

Both sign columns are uniform. The footprint says π0 > π0.5 on every faculty because π0's footprint
is uniformly ~0.010 higher; the labels say π0 is more damaged on every faculty because π0 is
uniformly more damaged. **Effective independent tests = 1, chance 0.5, ~1 bit.** The within-unit
between-faculty spread is 0.0035 against a between-unit gap of 0.0115 — ratio **0.30**, matching the
pre-recorded K1 power caveat (faculty-specific range ≈42% of between-unit range) from the other side.

And the sign that generated the seal came from K1's ΔLOO = **+0.0410, CI [−0.7224, +0.1521],
p_perm 0.2014, verdict H_nothing-still.** The point estimate is positive; its CI is mostly negative.
Had it landed negative — well inside its own interval — the seal would have predicted π0.5 and read
0/3.

**K2 is a single coin flip that landed heads, off a direction K1 could not establish.** It is
consistent with the footprint direction. It is not evidence for it. The seal mechanism worked
exactly as designed — prediction emitted and hashed before any label was read — and what it
faithfully delivered is one bit.

### D3 — K4 census, and a control that validates the arithmetic

Excess over the analytic chance floor r/d at r=679:

| unit | energy | susceptibility | random (control) |
|---|---|---|---|
| π0 | **+0.0618** | +0.0281 | **−0.0000** |
| π0.5 | **+0.0325** | +0.0166 | **+0.0001** |

The `random` component lands **on** its analytic floor to four decimals in both units. That is the
check that makes the other two columns readable at all: if the control had drifted, the energy
excess would be uninterpretable. Energy > susceptibility > random for both units, with π0's excess
about twice π0.5's — pointing the same way as Arm S row 7's ENERGY-ALIGNED verdict, from an
independent instrument.

*Kept out of the aggregator on purpose.* `tessera_aggregate.py` fills the frozen §11 grid
mechanically; folding post-hoc magnitudes into it would blur what was pre-registered with what was
derived after. The result doc cites `tessera_derived` alongside each row instead.

---

## 2026-08-02 — PREDICTION, recorded before `tessera_x_lostnull` returns

Plotting F4 with the two nulls separated surfaced something the tables had not made obvious: **π0's
shuffle-EMERGENT null is 4–7× lower than every other pair's.**

| pair | shuffle-emergent @ L9 | @ L14 | measured LOST @ L9 | @ L14 | n_live @ L9 | fvu_after @ L9 |
|---|---|---|---|---|---|---|
| identity | 0.1838 | 0.2666 | 0.0000 | 0.0000 | 8920 | 0.013 |
| install | 0.1339 | 0.2342 | 0.0000 | 0.0000 | 4793 | 0.022 |
| ft-max | 0.2018 | 0.2653 | 0.0000 | 0.0000 | 9147 | 0.017 |
| ft-min | 0.1975 | — | 0.0000 | — | 7615 | 0.023 |
| π0.5 | 0.2152 | 0.2679 | 0.0000 | 0.0000 | 9914 | 0.029 |
| **π0** | **0.0296** | **0.1094** | **0.0199** | **0.0763** | 11286 | 0.006 |

π0 is the outlier on the *null*, not only on the measurement. Whatever makes its shuffled pairing
produce so few one-sided latents is a property of the π0 activation stream itself — note it also has
the **most** live latents (11286) and the **lowest** reconstruction error (fvu 0.006) of any pair.

### The prediction

**I expect π0's LOST to land INSIDE its own shuffle-LOST null, and the π0 erasure signal not to
survive.** Stated concretely, before the job returns:

- If shuffle-LOST tracks shuffle-EMERGENT for a pair — which is what a destroyed pairing should do,
  since it makes both sides one-sided symmetrically — then π0's LOST null is ≈0.03 at L9 and ≈0.11
  at L14.
- Measured LOST is 0.0199–0.0217 at L9 and 0.0745–0.0763 at L14.
- **Both sit below those numbers.** Ratio ≈0.7 at both sites.

If that is what comes back, the honest Arm X read becomes: *no unit in this lineage measurably loses
features, π0 included* — and the "π0 is the only unit that loses features" line from yesterday's
entry is retracted, not softened. The six exact zeros stand regardless; what changes is whether π0's
2–8% is a seventh zero-in-disguise.

**The observation that would kill this prediction:** shuffle-LOST comes back near identity's level
(≈0.18–0.27) or otherwise well above the measured values, in which case π0's LOST clears its own
null and the specificity result stands as written.

Identity is in the same job as the control: its real LOST is 0.0000 at 4/4 seeds, so whatever
shuffle-LOST it shows is pure instrument, and it calibrates how much LOST a destroyed pairing
manufactures on two copies of one model.

*Why record this at all.* The prediction cuts against the finding I have been reporting for two
days. Writing it down now is the only thing that distinguishes "the null came back and I read it
honestly" from "the null came back and I found a reason it was the right size." If I am wrong here,
that is the better outcome for the result and the worse outcome for my judgement, and both go in the
result doc.

---

## 2026-08-02 — the two W4 numbers TESSERA named in advance, read

The result doc committed at `8ae5c32` (2026-08-02T01:11-05:00) left this open, naming both the
quantities and the volume before any read: *"whether PG2's W4 'no new features' verdict — which used
this trainer at this same `CC_LR = 1e-4` — shares the degenerate-dictionary signature. Two banked
numbers settle it (`rel_norm_hist`, `n_live`, Modal `pg-results` volume). TESSERA asserts nothing
about W4 until they are read."*

Read them. Reads on the volume are free, so this cost nothing (`no_modal_credits` untouched).

### What W4 ran at, and what its dictionaries look like

All three banked artifacts — `w4_crosscoder/delta_crosscoder.json` and the two width controls —
report `steps = 4000, lr = 0.0001`. That is the A9 setting, the one P1 proved cannot recover a
planted 0.1111 at any width.

| artifact | layer | dict | n_live | live frac | frac r>0.90 | frac r<0.10 | shuffle-null max | banked verdict |
|---|---|---|---|---|---|---|---|---|
| d36864 | 5 | 36864 | 32462 | **0.881** | **0.00000** | 0.00003 | **0.00e+00** | RE_WEIGHTING |
| d36864 | 12 | 36864 | 32801 | **0.890** | **0.00000** | 0.00006 | **6.96e-05** | RE_WEIGHTING |
| d36864 | 20 | 36864 | 31361 | **0.851** | **0.00000** | 0.00000 | **2.14e-04** | RE_WEIGHTING |
| d32768 | 5/12/20 | 32768 | 29080/29506/28332 | 0.887/0.900/0.865 | 0.00000 ×3 | ≤7e-5 | ≤2.2e-04 | RE_WEIGHTING |
| d65536 | 5/12/20 | 65536 | 53966/54406/51237 | 0.823/0.830/0.782 | 0.00000 ×3 | ≤2e-5 | ≤2.2e-04 | RE_WEIGHTING |

78–90% of latents live at every width, and `n_live` tracks `dict_size` almost linearly
(32768→29080, 65536→53966) — a converged dictionary's live count saturates with width rather than
following it. TESSERA's A14 cells run 9–34% live on the same architecture.

**Verdict: 9/9 cells INSTRUMENT-VOID** (`tessera_w4_audit`), positive control **12/12
INSTRUMENT-OK**.

### Which leg actually discriminates — and it is not the one I expected

The rule had two legs. Leg 1 was P1's signature, operationalised with `delta_crosscoder`'s own cuts
(`RELNORM_EMERGENT_MIN = 0.90`, `RELNORM_LOST_MAX = 0.10`): are the classification tails empty?
Leg 2: can the shuffle null fire at all?

**Leg 1 fires on TESSERA's own cells too.** `frac r>0.90` is 0.00000 for identity, π0, π0.5, ft-max
and ft-min at both sites — a working, P1-certified instrument also puts no live latent above the
emergent cut on these pairs. Only `install` has any mass there (0.00021 / 0.00104), which is exactly
its emergent fraction.

So the tail-emptiness signature does **no** discriminating work. Everything rests on Leg 2:

| | shuffle-null emergent |
|---|---|
| TESSERA, A14 setting, 12 cells | **0.030 – 0.272** |
| W4, A9 setting, 9 cells | **0.000 – 0.000217** |

Three orders of magnitude. A shuffle-pairing null destroys token correspondence and therefore *must*
manufacture one-sided latents; W4's returned zero. Its gate `gate_excess_over_null: False` was
comparing 0.0 against a null of 0.0 — and `excess_over_null_mean: 0.0` is printed in W4's own
artifact.

**This is the house "signals that cannot fail" failure with a documented instance.** It was visible
in W4's banked artifact the day it was written, without any of TESSERA's work: a null reporting
exactly zero is not a null that passed, it is a null that never ran. Had the positive control not
been part of this rule, I would have voided W4 on Leg 1 and voided TESSERA's own arm along with it.

### Scope — what this does and does not say

**It bounds what W4's measurement could detect. It is not a claim that PG2 gained features.** An
instrument that cannot see a planted signal is equally silent whether or not one is there. The
correct re-scope of W4's banked verdict is **UNMEASURED**, not reversed.

W4's own width control (d=32768, d=65536) could not have caught this: P1 established the failure is
width-independent, and the width sweep reproduces the same degenerate dictionary three times.

TESSERA's install hop is the nearest thing to a re-measurement, at a certified instrument: emergent
**0.0013 (L9) / 0.0087 (L14)** against shuffle nulls of 0.134 / 0.234, versus an identity band of
exactly 0. Small, non-zero, and above the control — so a creation hop *does* add a little. That is
the PG1 hop, not W4's PG2 hop, so it is an analogue and not a replication.

---

## 2026-08-02 — my prediction named the wrong null. Correcting it BEFORE π0's number lands

First cell back: **identity L9 shuffle — emergent 0.1871, LOST 0.1929.** (The emergent value
reproduces the banked 0.1871 exactly, a third instance of cross-instance bit-reproducibility.)
Shuffle-LOST does track shuffle-emergent, which was my prediction's premise. π0's shuffle cells are
still training, so its number is not yet seen.

Went back to the frozen rule while waiting. `tessera_core.fraction_verdict`, docstring, verbatim:

> The identity pair is the only calibration that can fail: it is the SAME model on both sides, so
> any "emergent" fraction it reports is manufactured by the instrument. **A real emergent fraction
> must clear that band**; a survival fraction must not fall below its lower edge.

**The operative null for a fraction in this design is the IDENTITY BAND. The shuffle null's job is
to show the statistic can fire at all.** That is exactly the role I gave it four hours ago when
voiding W4 — "a null that cannot fire is not a null" — and I then turned around and used it as a
threshold here.

So my prediction was tested against a null the spec never designated for this quantity.

- Identity band for LOST: **[0.0, 0.0]**, n=4, every identity seed exactly 0.0000.
- π0's LOST: **0.0217 (L9), 0.0745 (L14)**.
- Under the frozen rule, π0's LOST reads **ABOVE-IDENTITY-BAND** — the erasure signal stands.
- Shuffle-LOST is the *range* check: identity's 0.1929 proves the LOST statistic can report a large
  value, which is what W4's could not.

**This is not a post-unblind rule swap.** The identity band was the frozen rule the whole time; my
journal entry introduced a comparison that was never in the spec, and π0's shuffle-LOST — the number
my prediction turns on — has not been read. What changes is my claim about what that number will
mean, and it changes *before* seeing it. I am recording it here rather than after, because after
would be worthless.

**What I still expect, restated on the right null:** π0's LOST clears the identity band at both
sites and the specificity result stands. **What I got wrong:** treating "inside the shuffle null" as
disqualifying. A real pair sits between perfect correspondence (identity, LOST = 0) and destroyed
correspondence (shuffle, LOST ≈ 0.19); landing between them is the expected shape of a genuine
partial signal, not evidence against one. π0's 0.0217 is ~11% of the way from perfect to destroyed.

**The gap was bigger than I first wrote.** `lost_verdict` was not merely missing a shuffle null — it
was never computed against *anything*. `tessera_x.py` v1 built an identity band for
`emergent_fraction` only and scored only that. So LOST had no identity band (never computed) and no
shuffle null (computed, discarded at storage). **Both** legs were absent. Fixed: the job now builds
`identity_band_lost`, emits `lost_verdict`, and records `lost_range_verified` from the shuffle side.

*The pattern this session, now four for four:* the `steps` field, the discarded shuffle-LOST, the
missing LOST band, and W4 — every one a correct computation with a wrong or missing label around it.
Add this entry to the list, since naming the wrong null is the same failure one level up.

---

## 2026-08-02 — `tessera_x_lostnull` died on a bug I wrote four hours earlier

`exit=1` after 2 of 4 cells. The traceback:

```
File "/opt/pg/repo/infra/aws_pg/jobs/tessera_x.py", line 345, in main
    assert fr, "the identity pair produced no fractions — every other pair's band is gone"
AssertionError: the identity pair produced no fractions — every other pair's band is gone
```

`--shuffle-only` writes no `seeds` key **by design** — that was the whole point, so downstream could
not mistake a null-only run for a measured cell. The identity-band builder reads exactly that key
and asserts it non-empty. Both pieces are correct in isolation; I added the flag without excluding
the labelling stage it makes inapplicable.

**The assert did its job.** It refused to build a band from nothing rather than emitting an empty or
degenerate one, and it named the consequence in its own message. Cost: ~2 GPU-h and the two π0 cells
this job existed to measure. Identity's two cells were banked incrementally before the crash and
survive:

| cell | shuffle emergent | **shuffle LOST** |
|---|---|---|
| identity L9 | 0.1871 | **0.1929** |
| identity L14 | 0.2610 | **0.2670** |

Both emergent values reproduce their banked counterparts exactly (0.1871, 0.2610) — the third and
fourth instances of cross-instance bit-reproducibility.

Fix: `--shuffle-only` now skips the band construction and the labelling loop outright. Relaunched
for π0 only (`tessera_x_lostnull2`, `i-0a8d17edf5ef5e0d8`, 2 cells ≈ 1.8 GPU-h) in the same turn as
the commit.

*The incremental-save rule paid again.* `rep["pairs"][pname] = prec; _w()` after every cell is why a
crash at the labelling stage cost the unrun cells and nothing else. This is the third program where
that pattern has saved banked work.

### A benign error string, checked rather than assumed

The log also carries `Error during final validation: object of type 'NoneType' has no len()` before
each SHUFFLE line. Checked before attributing anything to it: it appears **16×** in `tessera_x_c`
(once per training, in the run that produced every banked Arm X number) and **2×** in
`tessera_x_p1final`, the run that PASSED the P1 gate by recovering a planted fraction. It is
`dictionary_learning`'s trainSAE printing when no validation set is passed. Pre-existing, benign,
and now recorded as such so the next reader does not spend the same minutes on it.

---

## 2026-08-02 — π0's shuffle-LOST is 0.4122. My prediction's premise was false.

`tessera_x_lostnull2`, π0 L9: **shuffle emergent = 0.0283, shuffle LOST = 0.4122.** (The emergent
value reproduces the banked 0.0283 exactly — fifth cross-instance bit-reproduction.)

### The premise, and what it actually is

I predicted: *"If shuffle-LOST tracks shuffle-EMERGENT for a pair — which is what a destroyed
pairing should do, since it makes both sides one-sided symmetrically — then π0's LOST null is ≈0.03
at L9."*

| pair | shuffle emergent | shuffle LOST | ratio LOST/emergent |
|---|---|---|---|
| identity L9 | 0.1871 | 0.1929 | **1.03** |
| identity L14 | 0.2610 | 0.2670 | **1.02** |
| **π0 L9** | **0.0283** | **0.4122** | **14.6** |

For identity the premise holds almost exactly — 1.03 and 1.02, the symmetry I argued for. For π0 it
fails by a factor of fourteen. **Destroying π0's pairing produces 41% before-only latents and 2.8%
after-only latents.** The asymmetry is the finding; the symmetry I assumed was a property of the
identity pair, and I generalised it from the one pair where both sides are the same model.

### Both readings of my prediction, stated plainly

- **On the null I named (the shuffle):** π0's LOST of 0.0217 is far inside 0.4122. My prediction's
  *conclusion* — "inside the shuffle null" — is **confirmed**, and confirmed for a reason opposite to
  the one I gave. I predicted the null would be ≈0.03 and it is **0.4122**, fourteen times larger.
  A conclusion that survives because its stated mechanism was wrong by 14× is not a successful
  prediction, and I am not going to score it as one.
- **On the frozen null (the identity band, [0.0, 0.0], n=4):** π0's LOST reads
  **ABOVE-IDENTITY-BAND**, as it did before this measurement. Unchanged.

### What the asymmetry says about π0 — a new observation, not a repair

A crosscoder trained on mismatched (PG1ᵢ, π0ⱼ) pairs allocates 41% of its live latents to structure
PG1's stream drives and π0's does not, and only 2.8% the other way. **π0's residual stream at L9
excites far less distinct structure than PG1's.** That also explains its unusually low shuffle-
EMERGENT (0.0283 against 0.13–0.27 everywhere else): there is little π0-specific structure to find
even when the pairing is destroyed.

So π0's measured LOST of 0.0217 sits at **5.3%** of what maximal decorrelation manufactures for its
own pair — the range check passes on π0 specifically, not merely by analogy to identity.

### The limitation this exposes, which is real and belongs in the result

The crosscoder cannot distinguish *"PG1 had this feature and π0 lost it"* from *"π0's stream never
excites this direction, so no latent was ever assignable to it."* Both present as before-only. Given
that π0's stream is measurably poorer in distinct structure, some of its 2–8% LOST is plausibly the
second thing rather than the first.

That limitation applies to every pair equally — and **ten of twelve cells across six model pairs
return exactly 0.0000**, so it does not generically manufacture LOST. It bounds the interpretation
of π0's number without touching the specificity.

*Awaiting L14 before the result doc's Arm X section is written.*

---

## 2026-08-02 — Arm X COMPLETE, and a miscount of mine, corrected

`tessera_x_lostnull2` exit=0. Every Arm X cell is now measured, and both LOST nulls are in.

### The complete Arm X table (12 cells, 6 pairs, 2 sites)

| pair | emergent L9 / L14 | **LOST L9 / L14** | LOST verdict | shuffle-LOST L9 / L14 | LOST ÷ own shuffle |
|---|---|---|---|---|---|
| identity | 0.0000 / 0.0000 | 0.0000 / 0.0000 | *(the band itself)* | **0.1929 / 0.2670** | 0.000 |
| install | 0.0013 / 0.0087 | 0.0000 / 0.0000 | INSIDE | — | — |
| ft-max | 0.0000 / 0.0000 | 0.0000 / 0.0000 | INSIDE | — | — |
| ft-min | 0.0001 / 0.0000 | 0.0000 / 0.0000 | INSIDE | — | — |
| π0.5 | 0.0000 / 0.0006 | 0.0000 / 0.0000 | INSIDE | — | — |
| **π0** | 0.0000 / 0.0000 | **0.0217 / 0.0745** | **ABOVE** ×2 | **0.4122 / 0.5996** | **0.053 / 0.124** |

The π0 asymmetry holds at both sites — shuffle-LOST ÷ shuffle-emergent is **14.6** at L9 and **5.75**
at L14, against identity's **1.03** and **1.02**. π0's own maximal-decorrelation range is the largest
of any pair measured, and its real LOST sits at 5.3% / 12.4% of it.

### The miscount

I wrote "six of seven units lose exactly zero" in the F4 caption and repeated it several times in
this session's reporting. **It is five of six pairs — ten of twelve cells.** Six pairs were measured
(identity, install, π0, π0.5, ft-max, ft-min); five have LOST exactly 0.0000.

The claim's substance is unchanged and the direction of the error was to *overstate the count*. It
survived several retellings because it lived in prose. The caption now computes `n_zero` and
`n_pairs` from the artifact at render time, so the figure cannot disagree with its own data again.

*Fifth instance this session of the same failure class: the number was right, the label around it
was wrong.* This one is mine rather than inherited, and it is the one that reached a figure.

### Bit-reproducibility, final tally

Six independent cross-instance reproductions, all exact:

| cell | banked | re-run | Δ |
|---|---|---|---|
| identity L9 s0 emergent | 0.1871 | 0.1871 | 0 |
| identity L9 s0 n_live | 8920 | 8920 | 0 |
| identity L14 s0 emergent | 0.2610 | 0.2610 | 0 |
| identity L14 s0 n_live | 3106 | 3106 | 0 |
| π0 L9 s0 shuffle emergent | 0.0283 | 0.0283 | 0 |
| π0 L14 s0 shuffle emergent | 0.1043 | 0.1043 | 0 |

Plus the merge's own duplicate check: **6/6 comparisons equal, max_abs_diff 0.0**. Twenty thousand
Adam steps on four separate L40S instances across three days, reproducing to the live-latent count.

---

# TESSERA-FIX (spec `2026-08-03_tessera_followup_fix_spec.md`, frozen `tessera-fix-freeze-2026-08-03`, sha256 `67ca8e92b2f5c4eb1f8b77ec92f3fae0bb1f0cee5b0a067d7b2312ea90668df0`, UTC 2026-08-03T13:56:48Z)

## 2026-08-03 — AF-1, AF-2, and C0 (terminal, free)

**AF-1 — the verbatim critic report is not on disk.** Searched all four worktrees, git history since
2026-08-02, and `outputs/`. Reproducing it "verbatim" from memory would fabricate another model's
text and attribute it to that model; not done. `2026-08-03_tessera_critic_report.md` is a **finding
register** reconstructed from the fix spec's own §3/§1.2 (user-authored *from* the report), citing
the source line per row. It preserves the stable finding numbers 1–17 the fold cites, and says
plainly that the wording is the spec's, not the critic's.

**AF-2 — C0's spec form is not runnable.** §2 defines C0 as `max|W_dec[0]−W_dec[1]|` over "the banked
identity crosscoder". No crosscoder **weights** were ever banked — `tessera_x.py` writes
`metrics.json` only. The banked `rel_norm_hist` is a sufficient statistic for the symmetry question
(`W_dec[0] ≡ W_dec[1]` ⟹ every live latent at r = 0.5 exactly ⟹ a single-bin histogram) **and** it
reads the dictionaries that actually produced Results 5 and 6, which a freshly trained one would not.

**Disclosure:** C0 ran before the freeze tag was cut. Its decision rule is verbatim from the
user-authored spec §1.2 and unchanged; the tag precedes C1/C2/C3/C4/C5.

### C0 — H_band-artifact **REBUTTED**, and the critic's conclusion **CONFIRMED** by a sharper mechanism

| pair | nonzero bins | r range | reach from 0.5 | ÷ 0.40 needed to score | can reach a cut |
|---|---|---|---|---|---|
| **identity** (all 4 seeds) | **2** | **[0.48, 0.52]** | **0.0200** | **0.05** | **False** |
| π0 | 40–42 | [0.04, 0.88] | 0.4600 | 1.15 | True |
| install | 40–42 | [0.10, 0.94] | 0.4400 | 1.10 | True |
| π0.5 | 40–41 | [0.10, 0.92] | 0.40–0.42 | 1.00–1.05 | L14 only |
| ft-max | 32–39 | [0.10, 0.88] | 0.34–0.40 | 0.85–1.00 | False |
| ft-min | 38–40 | [0.12, 0.92] | 0.38–0.42 | 0.95–1.05 | L9 only |

The identity decoder halves are **not** identical — two nonzero bins, so `W_dec[0] − W_dec[1] ≠ 0`
and finding 3's stated mechanism is rebutted in writing. But the conclusion stands, by something
stricter: **identity's entire live population sits within ±0.02 of r = 0.5, and would have to reach
0.40 to touch either classification cut.** Its band is [0,0] by construction of the dictionary, not
by evidence about model pairs. Twenty times short.

Every other pair spans 32–42 bins and reaches 0.34–0.46. So **the zeros from install, π0.5, ft-max
and ft-min are informative — those dictionaries had the headroom and scored zero anyway** — while
identity's zero is not. Result 6's "clears the identity band" is therefore the wrong warrant even
though its five sibling zeros are the right evidence. C1 supplies the band that can actually fail.

*This is the second time in TESSERA that a null was arithmetically fine and structurally incapable of
reporting the outcome it was supposed to guard (the first: A12's Haar null, Result 4).*

## 2026-08-03 — PREDICTION for C4, recorded before the recount

C4 adds A12's missing symmetric branch: `overlap < ft_ref p2.5` ⇒ **BELOW-FT-REFERENCE**, i.e. the
two writes avoid each other *more* than two unrelated fine-tunes do. The banked
`ft_reference_null.per_key` already carries `p2.5`, so this is a pure recount of `tessera_s_full2` —
no new measurement, and the numbers exist before the rule is applied. Stating the expectation first
anyway, because the branch is new and I could otherwise read whatever lands as expected.

Banked medians (Result 4) against a representative FT-reference key (median 0.0764, p2.5 0.0415,
p97.5 0.1481):

| pair | median overlap | vs FT-ref median |
|---|---|---|
| pi0~pi05 | 0.04743 | well below |
| install~pi05 | 0.05544 | below |
| install~pi0 | 0.06436 | below |
| pi05~ft24 | 0.06216 | below |
| pi0~ft24 | 0.08401 | ≈ at |
| install~ft24 | 0.14750 | well above |

**Prediction:** H_hops-disjoint-below-ft **FIRES partially**. The three lineage hop–hop pairs carry
real BELOW-FT-REFERENCE counts, ordered `pi0~pi05` > `install~pi05` > `install~pi0`; the `~ft24`
pairs mostly do not, and `install~ft24` shows none. I expect a minority of cells per hop–hop pair
(the medians sit above p2.5, so a full sweep is not on), which would make this a real but modest
lead rather than a headline.

**What kills it:** hop–hop BELOW counts at or near zero across all three pairs — then the one-sided
A12 branch hid nothing and the lead dies, recorded.

## 2026-08-03 — C4: the lead FIRES, harder than predicted. Result 4 changes materially.

| pair | hop–hop | n | **BELOW FT-ref** | fraction (chance 0.025) | inside | above |
|---|---|---|---|---|---|---|
| pi0~pi05 | ✓ | 126 | **79** | **0.627** | 47 | 0 |
| install~pi05 | ✓ | 126 | **71** | **0.563** | 55 | 0 |
| install~pi0 | ✓ | 126 | **63** | **0.500** | 63 | 0 |
| pi05~ft24 | | 108 | 40 | 0.370 | 68 | 0 |
| pi0~ft24 | | 108 | 26 | 0.241 | 82 | 0 |
| install~ft24 | | 108 | 15 | 0.139 | 87 | 6 |
| **all** | | **702** | **294** | **0.419** | 402 | 6 |

**H_hops-disjoint-below-ft: FIRES.** 213/378 hop–hop cells, against a chance rate of 0.025.

**Scoring my prediction honestly.** Right: the direction, the ordering (`pi0~pi05` > `install~pi05` >
`install~pi0` — exactly as written), and that the `~ft24` pairs would mostly not fire (0.14–0.37, all
minorities, and the only ABOVE cells in the whole sweep are `install~ft24`'s 6). **Wrong: the
magnitude.** I predicted "a minority of cells per hop–hop pair… a real but modest lead". It is a
**majority** on every hop–hop pair, 20–25× chance.

### Why the one-sided rule hid this, precisely

A12's demotion tested `not beats_ft_ref`, i.e. `overlap ≤ p97.5`. **A cell below p2.5 satisfies that
too.** So every one of these 294 cells was labelled ENERGY-ALIGNED — literally "inside the unrelated-
FT reference" — while sitting *below* the reference band. The label asserted the opposite of the
measurement, on 42% of the sweep.

### What Result 4 now says

The old sentence — "the overlap is what any two large writes on these models produce" — is true of
the upper tail and **false of the lower one**. Corrected reading:

> Against Haar alone every cell reads SHARED-CHANNEL; that excess is generic. Against the unrelated-FT
> reference, **the lineage hop writes overlap each other LESS than two unrelated fine-tunes of the
> same model do, on 213 of 378 hop–hop matrices (chance 0.025)** — and the effect is ordered by
> lineage distance, strongest between the two VLA siblings and weakest across the install hop.

That is a structure claim in the *opposite* direction from the one A12 was written to guard against,
and it is the finding the branch could not report. It is a **census over banked numbers** — no new
measurement, no intervention — so it is labelled exploratory and is not in a BH family.

*Third instance in this program of a statistic that could not report one of its outcomes:* Haar-only
overlap (Result 4), the identity band (C0), and now A12's own upper-only branch. Every one was
arithmetically correct.

*Fix committed in `tessera_s_core.py` so future runs are symmetric; `tessera_c4.py` recounts the
banked run. `overlap_verdict` was already two-sided against Haar — only A12's layer on top was not.*

## 2026-08-03 — Arm F fold, Arm G gate, and a heading desync I created myself

**Arm F: 16/18 (baseline 0/17).** `tessera_fix_check.py` runs one mechanical check per finding
against the files. Two remain, both blocked for stated reasons: **3** needs C1's reference band,
**14** is gated on the re-audit per runbook step 10.

*The checker's own first run was the failure it exists to catch.* Three of three baseline passes
were spurious — unscoped checks matched "TESSERA" inside the W4 re-scope row, "m=5" anywhere in the
doc, and "overlap" from Result 4's title. Section-scoped now, and reading artifacts rather than the
sources that emit them.

**Arm G: consistency gate 5/5** — after G1 and G2 were found wrong on their first run (literal
globbing of `{prereg,journal,result}.md`; no understanding of `W1–W15` range notation). Their
remaining five failures were real: `GATE3`, `XGEN-FPERP`, `invariant_core-TRIV`, `N5`, `N5c` all had
registry rows and no ledger coverage. `GATE3` is a **DEAD practical verdict** and
`invariant_core-TRIV` is the triviality control for the very subspace Result 3 measures — the two
most costly things to lose. Added with pointers.

### The desync I created

After folding the bodies I checked the headings, and **five of eleven still asserted the pre-critic
story**:

| result | heading said | body now says |
|---|---|---|
| 3 | "enter it at 0.388× the rate" | the denominator is wrong; C3 supersedes |
| 4 | "not a lineage-specific channel" | a majority of hop–hop cells sit BELOW the FT reference — that IS lineage-specific |
| 6 | "loses features" | "erasure" is unlicensed pending N4 |
| 7 | "does not predict faculty survival" | INSTRUMENT-SUSPECT; N3 fired at 82% |
| 8 | "returns one bit" | ≈0 bits |

A reader who skims headings would have taken away exactly the claims the fold retracted. This is the
same artifact-desync class as figures silently keeping pre-critic verdicts — the house rule names
figures, and headings belong in it. Re-synced, and check **18** now fails if any of the five
reverts.

*Sixth instance this program of a correct computation with a wrong label around it — and the second
where the label was mine, written after I already knew better.*

## 2026-08-03 — AF-5: C5's PG2 reference band is not constructible the way the spec assumes

Spec §2 C5: *"plus one PG2 sibling reference pair for its own band (same construction as C1)"*.

C1's reference pair is `(ft-aokvqa-da, ft-refcoco-seg)` — **two different fine-tunes of the same
base**, which is what makes it a nonzero-width band with no descent relation. Queried the HF API for
the PG2 family:

- **PG2 3b fine-tunes released: exactly one** (`google/paligemma2-3b-ft-docci-448`; the `-jax`
  entry is the same weights).
- PG2 3b non-FT variants: `pt-224`, `pt-448`, `pt-896`, `mix-224`, …

**One fine-tune cannot make a sibling pair.** Running C5 against `pt`/`mix` alone would read PG2's
emergent fractions against *no* achievable band — which is exactly the defect C1 exists to repair,
repeated in a second lineage. Not doing that.

**The pair that does work, and why it is not free.** `mix-224` and `ft-docci-448` are both
adaptations *of* `pt`, so `(mix, ft-docci)` is a genuine sibling pair. Their resolutions differ
(224 vs 448 ⇒ different image-token counts), which breaks token-for-token pairing — but the house
swap-shell pattern already solves this: install each unit's **decoder** into one fixed `pt-224`
shell and forward identical inputs, exactly as `plenum_units.install_unit` does for PG1's FTs. That
machinery is PG1-specific (`lacuna_shell` + `plenum_units` are bound to PG1's key layout and its
257216-vs-257152 embedding trap), so C5 needs a PG2 shell port before it can run.

**Decision: C5 stays in the open-cell census, unfunded-in-practice, with the construction named.**
The spec anticipates this — *"the fold never blocks on C5"* (§7). The census row is updated from a
bare cost to the actual recipe: *PG2 swap-shell port + `(mix-224, ft-docci-448)` decoders in a
`pt-224` shell as the reference pair, then the two lineage pairs.* Recording the constructibility
result is worth more than a C5 run with an unfailable band would have been.

*This is the fourth time in two days that the fix for a bad null was "find a comparison that can
actually differ." It is becoming the most reusable thing this program has learned.*

## 2026-08-03 — post-fold artifact sweep: three figures were still asserting the pre-critic story

The house rule names figures specifically ("after a result-critic fold, REGENERATE figures — they
keep the pre-critic verdict"). Swept all six after the fold. **Three had drifted:**

| panel | title asserted | after the fold |
|---|---|---|
| **F7** | "above Haar everywhere, INSIDE the unrelated-FT reference" | C4 shows **294 of 702 cells sit BELOW that reference** |
| **F3** | "H_nothing-still" as a finding about curvature | N3 fired at 82% → **INSTRUMENT-SUSPECT** |
| **F6** | "the VLA hops write into the consensus core at 39% the rate of noise" | that denominator is retracted (finding 8); **magnitude NOT established** pending C3 |

F7 also had a **wrong denominator**: it counted `n_shared + n_energy` = 700, which silently drops
the 2 ANTI-ALIGNED cells. The sweep is 702. It now counts cells that have a reference at all.

And F7's rendering was actively misleading before the fix: plotting the reference p2.5/p97.5 in key
order made them look like a comb, because interleaved matrix types have reference values differing
3×. Matrices are now ordered *within each pair* by their own reference median, so the band reads as
a band — every cell still drawn (the complete-sweep rule is about coverage, not ordering) — and the
294 below-reference cells are ringed.

**Running tally of things in this fix that asserted more than their evidence supported: nine.**
The fold's own acceptance checks (3 spurious baseline passes), the consistency gate (2 checks wrong),
five result headings, three figure titles, one figure denominator. **Six of the nine were mine, and
written after I already knew the correct claim.** The measurements have held up throughout; what
keeps failing is the layer of labels on top of them, and it fails at every level that has one.

## 2026-08-03 — re-audit dispatched (spec §7 step 9, mandatory, different model)

Read-only. Given S3 access in the exact form the previous critic lacked (`--profile fuelos
--region us-east-1`), and instructed to treat `tessera_fix_check`'s output as its INPUT rather than
its substitute — a check can pass on a string match while the surrounding prose still asserts the
old claim.

Four things it is specifically pointed at:
1. whether the fold is real or cosmetic, per finding, hunting for surviving "erasure"/curvature/
   "one bit"/"n\*=580" language;
2. recompute ≥8 quoted numbers from S3 artifacts rather than trusting the docs;
3. attack C0 and C4 — in particular whether C4's 294/702 licenses "the lineage writes avoid each
   other more than unrelated fine-tunes do", or whether a systematic ΔW norm/rank difference between
   hop pairs and FT–FT pairs produces it without any avoidance;
4. verify each of AF-1…AF-5's *non-existence* premises independently — an amendment justified by a
   false premise is a serious defect.

It is told C1/C2/C3 are still running and that findings 3 and 14 are deliberately unfolded, so their
absence is not a defect — but any document *claiming* their results is.

## 2026-08-03 — the re-audit came back and found the same disease one layer out

An independent model, read-only, with S3 access. It recomputed ~45 numbers from banked artifacts
across Results 3–11 and FIX-1/FIX-2 — **every one matched exactly** — and verified AF-1…AF-5's
non-existence premises independently (including re-querying the HF API for PG2 fine-tunes). Its
verdict: *"the fold is real, not cosmetic, at the level the checker was built to verify — but the
checker's own narrow scoping let a second, smaller layer of the same disease survive."*

### The structural finding

**All 18 checks scope into `### Result N` sections. The §11 grid and the §8 IFF bar are neither.**
Five already-"PASSED" findings still asserted their pre-critic form in exactly those two sections —
the ones a reader is most likely to read in isolation:

| where | still said | should say |
|---|---|---|
| grid row 1 | `H_nothing-still` bare | INSTRUMENT-SUSPECT (N3 fired at 82%) |
| grid row 6 | `0.388× random` bare | magnitude NOT established, pending C3 |
| grid row 8 | `580` bare, under an `n*` header | high hundreds, ±8% band |
| IFF bar | "present-but-largely-unread-**with-minority-erasure**" | erasure not licensed — N4 never ran |
| IFF bar | K2 "carries one bit" | ≈0 bits |

My `erasure_ok()` searched for the literal string `"erasure term"`, so the compound
`minority-erasure` was invisible to it. Checks **19–24** now scope into the grid and the IFF bar.

### Three numeric defects, all confirmed against artifacts

- **Haar p97.5 quoted as 0.0325; the frozen artifact says 0.032660.** The 0.0325 is the layer-0
  SMOKE run's value, from the journal. No verdict moves — every hop–hop median (0.047–0.065) clears
  either — but quoting a smoke number as a frozen one violates the discipline this document asserts
  in its own header.
- **Result 10's "0.030 – 0.272" shuffle range.** Recomputed over all 16 banked shuffle values:
  **0.02834 – 0.27214**.
- **`results/tessera_w4_audit` did not exist on S3.** The job ran locally against Modal-volume
  inputs and its output was never synced, so one of the document's two most consequential results
  cited a path with nothing at it. Uploaded; the citation now resolves.

### The confound I should have disclosed and didn't

`subspace_overlap` compares only top-r=64 right-singular subspaces and is **magnitude-free**. The
three hop writes are categorically larger than a single-task fine-tune; if their singular spectra are
*flatter*, their top-64 captures a smaller, less concentrated slice of where the write lives, which
would depress hop–hop overlap relative to FT–FT overlap **with no avoidance mechanism at all**. The
FT writes are independently known to be tightly energy-located — by A12's own argument. Testing it
needs per-unit spectra, which **are not banked** (AF-3), so it is *unmeasurable rather than excluded*.
C4 is now stated as **consistent with** avoidance, not as having established it. Disclosed in
Result 4 and in the census; check 24 enforces it.

### MAP v2, and a gate that read a claim instead of counting

MAP.md's headline said `pending = 0` while **three rows carried the legend's own pending glyph** —
and G3 string-matched the headline, so it passed. All three arms have since completed: crosscoder →
`●`, n\* → `●`, curvature footprint → **`○` VOID-INSTRUMENT-SUSPECT** (N3 fired). The overlap cells
still carried A12's retracted one-sided reading and are corrected. G3 now counts glyphs.

**Tally: fifteen artifacts in this program asserted more than their evidence supported. None of the
measurements did.** Every single one was a label, a scope, a count, or a citation — and the fix each
time was the same move: make the check read the thing rather than a claim about the thing.

## 2026-08-03 — C4's interpretation does not survive its own data

The re-audit raised the spectral-concentration confound (B9) as unmeasurable-but-unaddressed. It is
worse than that. Sorting C4's per-pair fractions by **how many hop writes the pair contains**:

| pair class | hops in pair | fraction BELOW the FT reference |
|---|---|---|
| hop~hop | **2** | 0.500 · 0.563 · 0.627 |
| hop~ft24 | **1** | 0.139 · 0.241 · 0.370 |
| ft~ft (reference) | **0** | 0.025 by construction |

**Monotone and dose-dependent in hop count.** That is the signature of a *per-write property* —
which spectral flatness is — not of a *pairwise relation*, which avoidance is. Avoidance predicts
the hop~hop leg and is silent on why a hop~FT pair should land between hop~hop and FT~FT, unless one
also claims hops avoid unrelated fine-tunes. **One parameter explains all three levels; avoidance
explains one and needs an extra assumption for the second.**

And the ordering I cited as support — `pi0~pi05` > `install~pi05` > `install~pi0`, "ordered by
lineage distance" — is real but **second-order**, riding on the dose gradient. I presented it as the
main structure. It is not.

**C4 restated:** the arithmetic stands (A12 mislabelled 294 of 702 cells; that is not in doubt). The
interpretation — "the lineage writes avoid each other more than unrelated training does" — is
**NOT ESTABLISHED and is currently the less parsimonious of the two live explanations.** The
discriminating measurement is per-unit effective rank of hop vs FT writes; it needs the spectra AF-3
shows are unbanked. Priced in the census, with the note that those spectra are *computed and then
discarded* today — the identical failure as the shuffle-LOST field.

*This is the second time in this program that a finding I reported as a result was undone by
re-sorting numbers I already had.* The first was Result 3's 36/36 count. Neither needed new compute;
both needed asking what else produces this pattern. **The re-audit's value was not the eight defects
it listed — it was one sentence naming a mechanism I had not considered, which then took ten minutes
of arithmetic to turn into a downgrade.**

## 2026-08-03 — self-audit of the fix doc, and entry #22 for the catalogue

The re-audit went deep on the parent result doc and lighter on the fix doc, so I recomputed the fix
doc's own numbers from artifacts the same way. **22 of 23 matched exactly** — C0's identity reach
(0.0200), ratio (0.05) and bin count (2); C0's π0 reach (0.4600) and ratio (1.15); all six C4
per-pair counts (79/71/63/40/26/15) and fractions (0.627/0.563/0.500/0.370/0.241/0.139); the
294/702, 213/378 and 0.419 totals.

The one failure was **my checking script, not the doc.** It counted catalogue rows with
`^\| \d+ \| ` — which also matches the §4 prediction grid's eight numbered rows, giving 29 against a
prose claim of 21. Scoped to the catalogue section: **exactly 21, ids contiguous 1…21**, prose
correct.

**That is catalogue entry #22, and it is the purest specimen in the set:** an unscoped string match
in a verification script, written *in the same session* in which I diagnosed unscoped string matches
as the recurring defect, while verifying a table whose subject is that defect. The class does not
announce itself — it looks like a passing check until something forces the scope question.

*The lesson is not "be careful". It is structural:* **a check that matches text must name the region
it matches in, and the way you find out it doesn't is by making it disagree with something you can
count by hand.** Three of this program's checkers (fix_check baseline, G1/G2, this one) were caught
exactly that way, and none by inspection.

## 2026-08-03 — C2 at L9: the range guard earned its place, the positive control FAILED, and I found a defect in my own patch

### The numbers (`results/tessera_c2`, vqav2, n=400)

| side | unpatched | 95% CI | recon patch | destroyed patch | range verified | verdict |
|---|---|---|---|---|---|---|
| **L9 / pg1** (positive control) | 0.5675 | [0.5241, 0.6117] | **0.4250** — outside | 0.0008 — outside | ✓ | **FAIL** |
| **L9 / π0** (the adjudicating side) | **0.0000** | **[0.0000, 0.0000]** | 0.0000 — inside | **0.0000 — inside** | ✗ | **VOID-NO-RANGE** |

### AF-4 was not a formality

π0's unpatched VQA is **exactly 0.0000 with a zero-width CI**. The reconstruction patch reads 0.0000
and lands *inside* it. **Under A7 as frozen, that is a PASS** — and I would have concluded π0's
forward is readable and the erasure wording licensed. The destroyed patch also reads 0.0000, which
proves the metric cannot move on this side at all. **The guard converted a false PASS into an honest
VOID**, which is the entire reason it was written before the data.

### The positive control failed, so the instrument is VOID

Spec §5, controls table: *"C2 identity-side N4 (positive control) → fails → N4 VOID, Result 6 wording
falls back to scope-cap permanently."* It failed: patching PG1's own reconstruction into PG1's
forward costs **0.5675 → 0.4250**, far outside a CI of ±0.044.

So **Result 6's scope-cap wording is now permanent rather than provisional.** "Erasure" is not
licensed by anything, and C2 cannot license it — the pre-committed fallback, reached by the
pre-committed route.

### A defect in my own patch, found before reporting anything from it

`tessera_c2.py:160-161`:

```python
pair = torch.stack([flat, flat], dim=1)
pair[:, slot] = flat          # <- no-op: both slots already hold `flat`
```

The encode therefore sees a **self-paired** input `[x, x]`, not the true `[before, after]` pair. The
object patched in is `decode(encode([x,x]))[:, slot]`, which is a defensible thing to patch — at
single-model inference you only *have* one side — but it is **not** the paired reconstruction that
`fvu` measures.

**Consequence, stated so it is not claimed later:** the banked `fvu_before/after = 0.008` describes
the paired reconstruction, **not the object that was patched**. So I must NOT say "an FVU-0.008
reconstruction costs 25% of VQA" — tempting, and unsupported. The reconstruction quality of the
actual patched object is **unmeasured**.

**Do the verdicts survive?** Yes, both, and for reasons independent of which reconstruction was used:
- identity FAIL — whatever object was patched, patching it moved VQA far outside the CI, so the gate
  as implemented does not pass its positive control;
- π0 VOID-NO-RANGE — unpatched is 0.0000 with a zero-width CI; no patch of any kind can move it.

Recorded as **AF-6**, a disclosed deviation found by self-inspection rather than by a checker. It is
catalogue entry #23, and the first one in this program caught by reading my own code *before*
writing the claim rather than after.

*L14 still running; it cannot change the identity-side failure, which is what voids the instrument.*

## 2026-08-03 — "unmeasurable" was wrong. The C4 confound is MEASURED, and the avoidance reading is retracted.

I accepted the re-audit's framing that the spectral-concentration confound could not be tested
because per-unit spectra are not banked (AF-3). **That framing was wrong, and I should have checked
it instead of repeating it.** Spectra are not banked — but a *directly comparable concentration
statistic* is, on both sides of the comparison:

`cleave_core.mechanism_census(dW, bank, r, t)` returns an `energy` fraction and its analytic
`chance_floor` at ranks {20, 50, 350, 679}. **QUORUM ran it over 18 PG1 fine-tune donors**
(`quorum_arm0_{a,b,c}`) and **TESSERA's own K4 ran the same function at the same ranks over π0 and
π0.5** (`tessera_k24b`). `energy ÷ chance_floor` is exactly the flatness the confound is about.
Zero new compute.

### Energy concentration (1.0 = isotropic)

| | r=20 | r=50 | r=350 | r=679 |
|---|---|---|---|---|
| FT donors median (n=18) | **2.372** | 2.029 | 1.382 | 1.225 |
| FT donors range | [1.741, 2.680] | [1.619, 2.400] | [1.253, 1.544] | [1.160, 1.332] |
| HOP π0 | 1.807 | 1.709 | 1.337 | 1.186 |
| HOP π0.5 | **1.553** | **1.407** | **1.177** | **1.098** |
| hop ÷ FT median | **0.708** | 0.768 | 0.909 | 0.932 |

**Hop writes are less energy-concentrated than fine-tune writes at every rank, and π0.5 sits below
all eighteen FT donors at every rank.** That is exactly the condition a magnitude-free top-r overlap
needs in order to be depressed for hop pairs with no avoidance whatsoever.

### It predicts the part I had called lineage distance

Flatter ⇒ more depressed, and π0.5 is flatter than π0:

| pair | contains | frac below reference |
|---|---|---|
| pi0~pi05 | π0.5 + π0 | 0.627 |
| install~pi05 | π0.5 | 0.563 |
| install~pi0 | π0 | 0.500 |
| pi05~ft24 | π0.5 | 0.370 |
| pi0~ft24 | π0 | 0.241 |
| install~ft24 | — | 0.139 |

Within *both* classes the pair holding the flatter unit is the more depressed one. **One per-write
property reproduces all six values and the 2→1→0 dose gradient.**

### What stands and what does not

- **STANDS:** A12 shipped one-sided and mislabelled 294 of 702 cells. The symmetric branch is a real
  instrument fix and the arithmetic is not in question.
- **RETRACTED:** "the lineage writes avoid each other more than unrelated training does." A measured,
  banked competing mechanism explains the entire pattern with one parameter.
- **PREDICTION left on the record:** if flatness drives this, `install` — the one hop never censused
  — must be the *least* flat of the three, since the pairs containing it are the minima of both
  classes. Censusing the install write at these ranks tests it directly and cheaply.

*Caveats bounding strength, not direction:* the two censuses use different energy banks (QUORUM's
task banks vs K4's `caption` bank), so this is a strong indication rather than a matched comparison;
n_hop = 2.

### Catalogue entry #24, and it is a new class

Entries 1–23 were labels drifting from numbers. **This one is different: I accepted an
"unmeasurable" verdict without checking whether a different banked statistic measured the same
thing.** The re-audit handed me a mechanism and a reason it could not be tested; the mechanism was
right and the reason was wrong, and I repeated the reason in two documents before testing it.

*"Unmeasurable with the obvious instrument" is not "unmeasurable."* The discriminating number had
been sitting in a sibling workstream's artifact the whole time.

## 2026-08-03 — C2 COMPLETE: unanimous across all four cells

| side | unpatched | CI | recon | destroyed | range | verdict |
|---|---|---|---|---|---|---|
| L9 / pg1 | 0.5675 | [0.5241, 0.6117] | 0.4250 | 0.0008 | ✓ | **FAIL** |
| L14 / pg1 | 0.5675 | [0.5241, 0.6117] | 0.4725 | 0.0100 | ✓ | **FAIL** |
| L9 / π0 | 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.0000 | ✗ | **VOID-NO-RANGE** |
| L14 / π0 | 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.0000 | ✗ | **VOID-NO-RANGE** |

**2/2 controls FAIL, 2/2 π0 cells VOID-NO-RANGE.** No ambiguity anywhere. Frozen overall:
`INSTRUMENT-VOID`; `H_pi0-forward-readable` **NOT SUPPORTED**; *"'erasure' remains UNLICENSED and the
scope-cap wording stands."*

**AF-4 fired on both π0 cells, not one.** At each site the reconstruction patch reads 0.0000 and
lands inside a zero-width CI — a PASS under A7 as frozen, twice. The destroyed patch reads 0.0000
too, twice. Without the guard this arm would have produced *two* false PASSes and licensed the
erasure wording on doubled evidence.

*Kept for whoever runs a patch-back next:* the reconstruction costs less at L14 (0.5675 → 0.4725)
than at L9 (→ 0.4250), so patch damage falls with depth. Both still miss a CI of ±0.044 by an order
of magnitude, so N4 as frozen is a **strict** gate — strict enough that a working crosscoder fails
it on the model it was trained on. That is worth knowing before anyone designs the next one, and it
is reported as measured rather than used to argue the gate should be loosened (no post-unblind rule
swaps).

## 2026-08-03 — C1 at L9: the sibling band is a REAL zero, not a structural one

A band of [0.0, 0.0] is exactly what C0 taught me to distrust, so I ran C0's structural check on the
sibling pair before treating its zero as a null.

| pair | nonzero bins | r range | reach from 0.5 | ÷ 0.40 needed | can reach a cut |
|---|---|---|---|---|---|
| **sibling** (ft-aokvqa-da, ft-refcoco-seg) s0 | **38** | [0.140, 0.900] | **0.4000** | 1.00 | borderline |
| **sibling** s1 | **39** | [0.140, 0.920] | **0.4200** | 1.05 | **yes** |
| *identity, for contrast* | *2* | *[0.48, 0.52]* | *0.0200* | *0.05* | *no* |
| *π0, for scale* | *40–42* | *[0.04, 0.88]* | *0.4600* | *1.15* | *yes* |

**The sibling dictionary spans nearly the whole relative-norm range and reaches the classification
cuts — and still reports exactly zero before-only latents.** That is a null at zero *by measurement*.
Identity's zero is a null at zero *by construction*. They look identical in a table and are not the
same object at all.

Range-verified twice over, independently:
1. its own shuffle fires — **0.1994 / 0.1992** emergent, **0.1270 / 0.1271** LOST;
2. its live r-distribution reaches 0.40–0.42 from 0.5, against the 0.40 a cut demands — essentially
   π0's own 0.46.

### L9 band, and what it does to Results 5 and 6

| statistic | sibling band @ L9 | TESSERA reading @ L9 |
|---|---|---|
| emergent | [0.0, **0.00014**] | install **0.0013** — 9× the band top |
| LOST | [0.0, **0.0**] | π0 **0.0217** |

Seed agreement is tight: emergent 0.0 / 0.00014, LOST 0.0 / 0.0, shuffle to four decimals.

**Two unrelated fine-tunes of PG1 lose exactly zero features from each other**, measured on an
instrument that manufactures 0.127 when its pairing is destroyed. That is the achievable null Arm X
never had.

*The frozen rule is not applied until L14 lands and `tessera_c1_verdict` runs on the complete
artifact — it was written and dry-run against all three of its outcomes before any of this data
existed, and I am not going to pre-empt it by eye.*

## 2026-08-03 — C3: the denominator was wrong, and the right one gives the same number

| | median-of-ratios | ratio-of-medians | below 1.0 |
|---|---|---|---|
| D1, between-null (superseded) | 0.3880 | 0.453 | 36/36 |
| **C3, same-base control** | **0.3883** | 0.4968 | **36/36** |

Finding 8 was right in principle. D1's "random increase" differenced two independently-drawn nulls —
the 26-unit null mean minus the 24-unit null mean — which re-randomises the 24 shared units between
its terms instead of holding the real base fixed. C3 holds `G24_real` fixed and randomises only the
two VLA orientations, with per-**matrix** Haar seeds (finding 16) and a rebuilt-`G24` assert
requiring the reconstruction to reproduce the banked bottom-8 to rel < 1e-6 on all 36.

**The corrected control moves the headline by 0.0003.** `H_avoidance-magnitude` **SURVIVES**;
Result 3's magnitude is re-established rather than merely un-flagged.

### Two things I want on the record about this

**The registered point expectation missed, and it stays in the doc.** The fix spec predicted the
corrected ratio at **0.13–0.26** — i.e. that a proper control would reveal *more* avoidance. It
reveals the same amount. A pre-registered expectation that misses is evidence about the predictor,
and quietly dropping it is precisely what pre-registering it was meant to prevent.

**"The correction wouldn't have changed anything" was not knowable in advance.** It is knowable now
only because the correction was run. A defect whose repair confirms the original is not a wasted
repair — it is the only way that sentence ever becomes true. Finding 8 was right to demand it, and
would have been right even if the number had moved.

### Check 18 had to be loosened, and that is the interesting part

Check 18 forbade the string `0.388×` in Result 3's heading, because at the time that clause was
retracted. C3 re-established it, so the check began failing on a heading that is now **correct**.

The invariant was never "this string is banned" — it was *"does the heading match the body's current
state"*, and the banned string was a proxy that outlived the state it proxied for. Rewritten to
permit `0.388×` only when the heading also names the same-base control.

*Checks that encode a verdict rather than a relation rot the moment the verdict moves.* Checks 18,
20 and 24 have each now been rewritten to track state instead of freezing a wording — 24 three
times. That is not churn; it is the check doing its job while the claim is still moving.

## 2026-08-03 — pre-closeout state, recorded before C1's band completes

Five of six controls have reported. Recording the state now so the closeout is a comparison against
something written beforehand rather than a summary written afterwards.

| control | verdict | what it moved |
|---|---|---|
| **C0** | H_band-artifact REBUTTED | the identity band is *structurally* unable to report nonzero (reach 0.02 vs the 0.40 a cut needs) — Results 5/6 verdicts provisional |
| **C2** | INSTRUMENT-VOID, 4/4 cells | N4's positive control fails at both sites → **"erasure" permanently unlicensed** |
| **C3** | H_avoidance-magnitude SURVIVES | Result 3's magnitude **confirmed** on a same-base control: 0.3883 vs the superseded 0.3880 |
| **C4** | FIRES (arithmetic) | A12 was one-sided and mislabelled 294/702 cells |
| **C4-install** | PARTIAL | avoidance **NOT SUPPORTED** — measured flatness explains the dose gradient, not the ordering; my install prediction was wrong |
| **C5** | deferred (AF-5) | only one PG2 3b fine-tune exists, so the spec's reference pair is not constructible |
| **C1** | *in flight* | L14 s1 remaining |

### What C1 can still do, stated before it lands

The sibling band's **L9 half is measured**: emergent [0.0, 0.00014], LOST [0.0, 0.0], with its own
shuffle firing at 0.1994/0.1270 and a live r-distribution reaching 0.40–0.42 — so that zero is a
*measured* zero, unlike identity's. Against it, π0's LOST (0.0217) and install's emergent (0.0013)
both clear.

**L14's half is not measured, and the rule is paired-at-site.** Its shuffle already fires (0.2076 /
0.3064), so the instrument gate will pass at both sites. But the band itself decides:

- π0's LOST **inside** the L14 band ⇒ `H_pi0-loss-real` NOT SUPPORTED ⇒ **Result 6 downgrades to
  within-reference-noise**;
- install's emergent @L14 **inside** ⇒ `H_install-emergent-real` NOT SUPPORTED ⇒ **Result 5 retracts
  entirely** to "no measurement above reference noise".

L9 clearing does not carry L14. I removed the fallback that would have let it: the verdict job now
**VOIDs** a cell with no band at its own site rather than borrowing the pooled band, which it was
silently doing until a dry-run against the partial artifact caught it.

*One property that is already known not to be stable across sites:* the sibling pair's
shuffle LOST/emergent ratio is **0.64 at L9 and 1.48 at L14**. Identity's is ~1.0 at both; π0's is
14.6 and 5.75. Nobody should read that ratio as a property of a pair.

## 2026-08-03 — TESSERA-FIX CLOSED

`tessera_c1_sibling` exit=0 was the last compute in the program. Fleet empty, $0 idle.

**C1's band, and what it decided.** `(ft-aokvqa-da, ft-refcoco-seg)` — two PG1 siblings, no descent
relation — 2 seeds × 2 sites: emergent [0, 0.00014] @L9 and [0, 0] @L14; LOST [0, 0] @L9 and
[0, 0.00028] @L14. **A measured zero, not a structural one:** its own shuffle fires (emergent
0.199–0.208, LOST 0.127–0.319) and its live r-distribution spans 38–41 bins reaching 0.40–0.42
against the 0.40 a classification cut demands. Identity spans 2 bins and reaches 0.02.

Frozen §6 re-verdict, paired-at-site — **5 of 20 cells REAL**: π0's LOST at both sites (0.0217,
0.0745), install's emergent at both (0.0013, 0.0087), π0.5's emergent at L14 (0.0006, three latents
of 4880). `H_pi0-loss-real` **SUPPORTED**, `H_install-emergent-real` **SUPPORTED**. Both had
pre-committed downgrades written before the data and neither fired.

**What changed across this fix is the warrant, not the numbers.** Arm X's readings are identical to
what TESSERA reported; what they are read against is now two real, differently-trained models rather
than a band that could not have reported anything else.

### Final state

| | |
|---|---|
| Arm F | **25/25** (17 critic findings + 8 checks added during the fold) |
| Arm G | consistency **7/7**; MAP v3, RESEARCH_INDEX and README ledger rows written last per §3 row 14 |
| Arm C | C0 · C1 · C2 · C3 · C4 · C4-confound · C4-install reported; **C5 deferred** (AF-5) |
| amendments | AF-1…AF-6, each recorded before the work it governed |
| catalogue | **27 entries, 5 classes, zero wrong measurements** |
| artifacts | 17 cited, all banked in-repo (G7) and on S3 (G6) |

### The two retractions and the one confirmation, by the control that produced them

- **C3 confirms** Result 3's magnitude: 0.3883 on a same-base control against the superseded 0.3880 —
  a real defect whose repair moved the headline by three ten-thousandths. The registered expectation
  (0.13–0.26) missed and stays in the record.
- **C2 retracts** "erasure": N4's identity-side positive control FAILS at both sites, so the
  instrument is VOID and the scope-cap is permanent. AF-4's range guard converted two false PASSes
  into honest VOIDs on π0's zero-width CI.
- **C4 + the censuses retract** "the lineage writes avoid each other": all three hop writes are
  measurably less energy-concentrated than the FT family, reproducing the dose gradient but not the
  within-class ordering. My install prediction was wrong, which is how the over-retraction was caught.

*The thing worth carrying forward:* across 27 catalogued defects — labels, scopes, counts, citations,
interpretations, and one reason-not-to-look — **not one was a wrong measurement**, and the checkers
written to catch them were themselves wrong in both directions, three times passing falsely and four
times failing falsely. The only method that reliably worked was making a check disagree with
something countable by hand.

## 2026-08-03 — C6 was added to the spec after I froze it, and I missed it

The user amended the spec at **09:16**; I had copied it at **08:53** and frozen that copy. I never
re-checked the source. **The frozen hash is precisely what stopped me noticing** — a freeze protects
the analysis from the data, it does not protect the analyst from an amended contract. Re-frozen as
`tessera-fix-freeze-2026-08-03b` (sha256 `27064b9a…`); the amendment is purely additive, so
C0–C5, Arm F and Arm G are unaffected.

**Catalogue entry #28, and a sixth class:** *a frozen copy treated as the live document.* Distinct
from everything before it — not a claim outrunning evidence, not a checker mis-scoped, but a stale
input mistaken for the contract. The check that would have caught it is trivial and I did not have
it: **diff the frozen copy against its source before declaring an arm complete.**

### C6(c) — the correspondence gate PASSES, and says something on its own

| | |
|---|---|
| matrices corresponding | **36/36** |
| median overlap | **0.9109** |
| Haar p97.5 | 0.0325 |
| spread | 0.7535 – 0.9622 |

**PG1 and gemma-2b read q/k input subspaces overlapping at ~91%, 28× the Haar null.** The install
hop rewrites the weights substantially and barely rotates the input geometry those weights read.
That makes "the same core subspace" meaningful across the hop — so part (b) is well-posed rather
than a category error, which is exactly the question the gate was there to settle.

**AF-7** records the operationalisation, written before the run: the spec names the gate without
fixing its statistic, so I chose principal angles between the two models' top-64 q/k right-singular
subspaces, and recorded the two alternatives I rejected in the artifact rather than dropping them.

### Scope, adopted independently of C6

The amendment's §4.2 makes a point that stands whatever C6 returns: Result 3's core rests on **26
children of one checkpoint, 24 of them plausibly one Google recipe** — *unanimous within one family*,
not universal. Now stated in Result 3, with the four-rung ladder priced in the census.

**Rung 1 is NOT being run**, and that is a decision rather than an omission: the spec says census
rows are *"listed, not funded (except C5 and C6)"*. Running it would be scope creep against an
explicit contract line. It stays priced at ≈free, with the caveat the spec itself supplies — verify
the SAV units are full-FT first, because adapters are trivially avoidant.

## 2026-08-03 — the fork, resolved by the director; and G8 immediately finds a SECOND one

The director issued a **FORK NOTICE**: the executed FIX copy is authoritative, **C6 was never part of
the FIX program**, and C6 + the universality ladder move to
`2026-08-03_core_provenance_addendum_spec.md`. Done:

- the FIX spec in this worktree is restored to the **exact text** tagged
  `tessera-fix-freeze-2026-08-03` (sha256 `67ca8e92…`), with a fork notice added so both copies
  disclose the fork and name which is authoritative;
- C6's grid row is out of the FIX result, and the census row + Result 3's scope caveat now cite the
  **addendum**, not the FIX spec;
- the addendum is frozen as `core-provenance-freeze-2026-08-03` (sha256 `72dc62c6…`), registered
  prediction **ABSTAINED**.

**The director's addendum is better than my draft in four ways, and I am recording them because they
are the difference between a test and a test that can fail:** a **base-matrix control** on C6a
(if base matrices also fall below the band, it does not discriminate → CENSUS-ONLY); a **PG1 positive
control** on C6b (reproduce the known-LIVE band or the instrument is VOID); **ratio-of-medians**
alongside median-of-ratios; and `H_ill-posed` as a third hypothesis. It also caught a number I
invented — I set the ACT threshold at 1.10; FUNC's banked `act_live_ratio_threshold` is **2.0**.
Reading it from the artifact also supplied the anchors the positive control needs: PG1 at ACT mean
ratio **43.97** (k=8), dppl_unt **+49.138** vs random **+2.063** (23.82×).

*The flatness note in §2 is the sharpest thing in the document.* Because FIX C4 measured hop writes
as spectrally **flatter**, and a flat write puts ≈k/d of its energy in ANY fixed k-subspace, flatness
pushes this ratio **toward 1** — so it cannot manufacture avoidance, and a below-band reading is
**conservative** against the very confound that killed C4's interpretation. The confound cuts the
safe way here, and I would not have noticed.

### G8, and the second fork it found immediately

G8 (`no undisclosed drift between a frozen spec copy and its source`) was written *because* of this
episode. It fails on **undisclosed** drift and passes a **disclosed** fork noticed in both copies —
§5.1(b) — because a gate whose only passing state is "never fork" is not the rule the director wrote.

On its first honest run it passed the FIX fork and **failed on `2026-07-31_tessera_program_spec.md`**:
the TESSERA program spec had drifted too, undisclosed, since **2026-08-01**. Opposite direction from
the FIX case — my executor copy was *newer*, carrying the pre-freeze amendments A1–A14, and the
authoring copy was a stale Jul-31 draft with **no §15 amendments section at all**. Six unique lines,
every one of them the original text an amendment had replaced.

So the same class of drift had been sitting there for two days, silently, on the spec that governs
**the entire TESSERA program** — and nothing would ever have surfaced it. Synced the source to the
frozen executor copy (not the reverse: editing the executor copy would break the hash the freeze tag
records). All three now agree at `1175239a…` and the freeze verifies end to end. **Consistency 8/8.**

*Catalogue entry #29.* Same class as #28, found by the check written for #28, on a different
document, pointing the other way. A check earns its place the first time it fires on something you
were not looking for.

## 2026-08-03 — C6c reproduces under the addendum, and why my C6c is a SUBSTITUTE

Re-run under `core-provenance-freeze-2026-08-03`: **36/36 corresponding, median overlap 0.9109 vs
Haar p97.5 0.0325** — identical to the pre-fork run, as it should be, since the statistic did not
change.

**But it is not the spec's statistic, and that needs saying plainly rather than sitting inside an
amendment field.** §2 asks for *"principal angles between the core basis in PG1 coordinates and its
transport to `gemma-2b` coordinates"*. **No transport map is defined**, and between two 2048-wide
residual streams of the same lineage the only natural one is the **identity on coordinate indices** —
under which the comparison is a basis against itself and returns **1.0 by construction**. A gate that
returns 1.0 whatever the models do is the exact failure class this program has catalogued nine times.

So AF-7 substitutes the non-degenerate question the gate exists to ask: *do PG1 and gemma-2b actually
READ comparable q/k input subspaces?* — principal angles between their top-64 right-singular
subspaces against the Haar null. It passes at 0.9109 vs 0.0325, and the two alternatives I rejected
are banked in the artifact.

**This is a substitute statistic and is labelled as one.** If the director intended a specific
transport (e.g. by the install write's own singular vectors — which I rejected as circular, since
that is what C6a measures), the gate should be re-run under it and this reading discarded.

*What the number says regardless of which statistic is right:* the install hop rewrites the decoder
substantially and **barely rotates the input geometry those weights read** — 91% subspace overlap
between parent and child. That is a fact about the install hop worth keeping whatever C6 concludes.

## 2026-08-03 — catalogue entry #30: I quoted a count ahead of its artifact

I had been saying "twenty-nine catalogued defects" in conversation for several turns. **The catalogue
table held 27.** Entries #28 (the FIX spec fork) and #29 (the older TESSERA spec drift G8 found)
existed only in the journal.

Check 25 did not catch it, and it was right not to: it verifies the table's rows are contiguous and
match *the table's own prose count*, which they did. Nothing in the repo was inconsistent. **The
inconsistency was between the artifact and what I was saying about it** — the one surface a
repo-scoped check cannot reach.

That is the identical defect, one level further out than #22 (my verification script's unscoped
regex) and #14/#15 (the summary sections outside the checks' scope). Table now at **30**, contiguous,
prose agreeing, check 25 green.

### And the claim itself, verified rather than repeated

I have also been asserting "not one of them was a wrong measurement." Checked it mechanically
against every entry's class column rather than trusting the sentence:

```
wrong field recorded · quantity not persisted · verdict never computed · wrong null named ·
premise false by 14× · miscount · unfailable gate · unscoped string match · checker wrong ×2 ·
heading/body desync · artifact desync · silent undercount · summary not in check scope ×2 ·
smoke value quoted as frozen · imprecise recompute · broken citation ×2 · claim vs. count ·
checker read a claim · interpretation outran data · unscoped string match · wrong object patched ·
"unmeasurable" accepted untested · over-retraction · checker wrong about what it checks ·
frozen copy treated as live ×2 · count asserted ahead of its artifact
```

**Entries whose class is a wrong measurement: NONE.** Thirty for thirty. The claim survives its own
check — which is the only reason it is worth making.

## 2026-08-04 — CORE-PROVENANCE reconciled: `H_inherited`, on the causal leg alone

Director's reconciliation note folded. **Verified ERLANGEN's C6b from S3 rather than taking the note
on trust** — and the first artifact I opened (`erlangen_c6b`) *contradicted* it: base ppl 45.849,
`gemma1_load_bearing: false`, label "H_settled-leg". That is the **pre-fix** run. The BOS-corrected
one is `erlangen_c6b2`, and every number in the note checks out:

| arm | base ppl | core ablation | matched-random | ratio |
|---|---|---|---|---|
| PG1 positive control | **22.222** (anchor ≈22.4) | +13.360 | +0.263 | **50.88×** |
| `gemma-2b` | 11.790 | **+4.509** | +0.086 | **52.58×** |

`instrument_valid` ∧ `gemma1_arm_sane` ∧ `gemma1_load_bearing` all true. Checking the wrong prefix
first is exactly why "verify from the artifact" means *the right* artifact — a lesson this program
has now learned in both directions.

**Three actions, done:**

1. **C6b here is `VOID-INSTRUMENT-SUPERSEDED`, not open.** Two defects, both mine: no BOS (base ppl
   51.8 — the same pathology ERLANGEN measured at 45.8 pre-fix, same random-ablation-improves
   signature) and the PG1 positive-control arm described in the artifact but never wired.
2. **One registry row**, verdict `H_inherited`, provenance = this worktree's C6c + ERLANGEN's C6b,
   with **C6a explicitly census-only** so the verdict visibly rests on the causal leg alone.
3. **Clause 3 adopted and made mechanical**: `claimed-by` markers on dispatched rows, enforced by new
   consistency check **G9**. Clauses 1–2 stopped divergent *copies*; they did not stop divergent
   *executions*.

**A correction to my own VOID diagnosis, from the note:** I compared 51.8 to "~13.7 the repo records"
— conflating `gemma-2b`'s own text ppl (ERLANGEN's corrected base: 11.79) with PG1's blank-image
anchor (22.4). The baseline was wrong; my reason for saying so was not.

*What the duplicate execution actually demonstrated.* It cost a GPU cycle and produced two
contradictory C6b verdicts — and **neither executor smoothed the conflict over.** One caught the BOS
trap and fixed it; the other hit the same trap, could not adjudicate, and VOIDed loudly rather than
shipping the opposite answer. The system produced a contradiction and surfaced it. That is what the
machinery is for, and it is the one part of this episode that needed no repair.

**Gates: consistency 9/9 · TESSERA-FIX 25/25.**

### Next compute, unchanged

1. **The deadlock test** — per-batch gradient mean-vs-variance into the q_proj core. Prediction:
   *small mean, huge variance.*
2. **Rung 3** — does Gemma-2 have an inherited core, now that a valid consensus is known to need
   **≥ d/rank** fine-tunes, which the Gemma-2 side can satisfy.
