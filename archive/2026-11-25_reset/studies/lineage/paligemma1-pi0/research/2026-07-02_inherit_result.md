# INHERIT — result: is the control read inherited? (origin · type · identity · content of S_action)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Fills the frozen prereg** `2026-07-02_inherit_spec.md` (tag `inherit-freeze-2026-07-02`, UTC
2026-07-02T17:39:32Z). Every number recomputed from `results/inherit_*/*.json` at the freeze SHA;
never transcribed from prose. Lineage firewall: PaliGemma-1 → π0.5 (Gemma-1, 18L, d=2048) — no
number/axis shared with the PaliGemma-2 study.

Prereg: `2026-07-02_inherit_spec.md` · Journal: `2026-07-02_inherit_journal.md`
Parents: CTRLIFACE (`2026-07-01_*`), invariant_core-FUNC + conserved-core (`2026-06-18/19_*`).

---

## Verdict

**The π0.5 controller's backbone read is INHERITED from pretraining — but it is a distinct,
distributed, early-layer, generically-critical subspace that is NEITHER the vision-language
computation NOR the conserved addressing primitive.** Exploratory-strong on origin (the
pre-registered forward transport gate failed its validity check, so the origin claim is exploratory,
not confirmatory); the transport-free confirmatory arms establish the two dissociations. **IFF-bar
(predictive ∧ novel ∧ practical): NOT cleared → DIAGNOSTIC** — the read is distributed/high-dim and
its exact directions are flow-noise-unstable, so no cheap protection-based reuse handle opens (the
same wall CTRLIFACE hit). The finding NAMES the origin and relations of the control read; it does not
deliver a practical win.

Two of the pre-registered instruments failed on control data and are reported as such (a process
win, not buried): the **CKA transport gate** (weak instrument — residual-stream cumulativity) and the
**VQA-RF scale** (mis-scaled floor); the **Arm O** mass-matched-tail was confounded by extreme
spectral concentration. The pivots were pre-specified and executed; the seal was preserved.

---

## Numbered Results (each quotable standalone; caveats follow the claim)

**Result 1. Transported π0.5 `S_action` is load-bearing in PaliGemma-1 at layer 0 — the directions
pre-existed before robot training (exploratory).** Ablating the frozen `S_action` span at L0 raises
PG1 blank-image wikitext perplexity from 20.8 to **49.8 (+29)** vs an energy-matched random subspace's
**+3.2** (≈9× beyond the matched-null), and craters PG1 VQAv2 beyond em-random at high rank (gap +0.09
at k=64, +0.30 at k=128). *Caveat:* the forward transport gate was red (Result 6), so this is a
discovery-half exploratory read, not a confirmatory claim; the sealed half was not touched.

**Result 2. The inheritance is a property of the action-sensitivity subspace FAMILY, not one noise
draw.** An independent same-recipe re-estimate of `S_action` (46% subspace overlap with the frozen
bank at k=128) craters PG1 at L0 at least as hard (VQA 0.058 vs the frozen bank's 0.234 at k=128).
So the low reproducibility of the exact basis (Result 8) does not undermine inheritance — any draw of
the family transports.

**Result 3. The control read is DISTRIBUTED / high-dimensional, not a low-rank interface.** The PG1
crater appears only at high rank (no VQA signal at k≤16; the effect grows monotonically with k) — the
same H_distributed signature CTRLIFACE found for π0.5 itself. *Caveat:* the ppl channel is sensitive
at k=16 (Result 1) while VQA is not, because VQAv2 is language-prior-dominated (thin dynamic range,
Result 7).

**Result 4. π0.5 robot control does NOT depend on PaliGemma-1's VL-read — the control read and the VL
computation are dissociated (confirmatory, transport-free).** Ablating `S_vl` (the directions
load-bearing for PG1's vision-language next-token loss, estimated natively on PG1) during π0.5
rollouts leaves control intact at both layers: RF = **0.95** [0.83, 1.17] at L0 and **1.10**
[0.88, 1.75] at L14, indistinguishable from an energy-matched random ablation (`bidirectional_inherit
= False`). So the controller inherited generic backbone structure, not the VL task module.

**Result 5. The control read is NOT the conserved addressing primitive `U_unt` — separate both
causally and geometrically (confirmatory).** Ablating `U_unt` on the q/k inputs across all 18 layers
during π0.5 rollouts leaves control intact (RF **0.95** vs em-null 0.90; `causal_leg_pass = False`);
and `overlap(S_action, U_unt)` sits at/below a matched-random null band at the bite layers (L0
**0.0066** < null p95 0.0091; L14 0.0067 < 0.0089) — near-orthogonal. So PaliGemma-1 carries (at
least) two distinct load-bearing input subspaces — `U_unt` (conserved across fine-tunes; +49 ppl) and
`S_action` (what the controller reads; +29 ppl) — and they are different directions.

**Result 6. Robot training conserves `U_unt` — the primitive all 24 PG1 fine-tunes avoid is also
avoided by the robot hop, most strongly at L0.** The robot-training weight change writes less into
`U_unt` than into a random subspace (mean ‖ΔW_q·U_unt‖/‖ΔW_q‖ **0.206** vs **0.250**; at L0 **0.028**
vs 0.250). Weight-side diagnostic; no behavioral claim.

**Result 7. The action-sensitivity Gram is spectrally TOP-HEAVY (a mass-level concentration
signal).** The top-64 eigendirections at L14 hold **77%** of the gradient-Gram mass (top-16 = 48%).
*Caveat — Arm O is otherwise inconclusive:* this concentration makes a mass-matched low-σ tail
degenerate (matching top-4's 22% mass needs ~1982 trailing directions → the "tail" ablation removes
nearly the whole residual and trivially destroys control), so the privileged-vs-spectral RF contrast
is confounded; it also had to use the re-estimated draw, whose top-16 is harmless in π0.5 (RF 1.0)
where the frozen bank's bit (RF 0.65).

**Result 8. `S_action` is flow-noise-stochastic — a nameable property of the gradient-subspace
instrument.** π0.5's flow-matching loss samples timestep+noise unseeded, so the activation-gradient
Gram is a random draw; frozen-bank vs re-estimate subspace overlap is **0.12 (top-1), 0.36 (top-16),
0.46 (top-128)** — far above the k/2048 random floor (a real subspace family exists) but far from a
canonical basis. The control read is a noise-robust family of overlapping action-sensitive subspaces,
not one basis.

**Result 9. The scene content the controller reads pre-exists in the same directions in PaliGemma-1
(descriptive).** A ridge probe for the 8-dim robot state (joints+gripper) on the transported
`S_action` directions in the PG1 twin gives held-out R² **0.766** vs **0.498** for equal-k random
(+0.27); in π0.5 both are saturated (0.974 vs 0.961) because the policy residual is state-dense.
Exploratory (#7).

**Result 10. Two pre-registered instruments failed their validity checks on control data (reported,
not spun).** (a) The **CKA transport gate** is red — matched-layer CKA (L0 0.53, L14 0.42) does not
clear the mismatched-layer null p95 (0.554) — but this is a *weak instrument*: the residual stream is
cumulative, so pooled-residual CKA is layer-agnostic; the positive leg passes (transported top-σ
craters PG1 to 0.000) and the direct forward test (Result 1) proves transport carries real,
direction-specific structure. The frozen verdict stays H_stale-transport (no rule-swap); the direct
evidence is reported alongside. (b) The **VQA-RF scale** breaks for residual ablations (the scrambled
floor 0.468 sits above the destroyed-model score 0.000, so RF → −9); the fix is a dead-model floor,
applied in the exploratory read; the rollout-RF arms are unaffected.

---

## §11 prediction grid — filled 1:1 at unblind (author's blind predictions vs what landed)

| # | quantity | author's prediction | result | verdict |
|---|---|---|---|---|
| 1 | Arm G primary (L-primary) | H_inherited crater | L0: transported S_action craters PG1 (ppl +29 vs em +3; VQA +0.30 at k128) — **but forward gate RED → exploratory, sealed forward skipped** | **H_stale-transport (frozen); H_inherited (exploratory)** |
| 2 | Arm G secondary (L0-analog) | inherited (addressing-adjacent predates robot) | **L14 is FLAT** (S_action ≈ em at all k); the bite is at **L0**, not L14 — the author's layer guess was wrong | inherited locus = L0, not L14 |
| 3 | negative anchors | RF ≈ 1 (tripwire silent) | L6 0.746, L15 0.987; tripwire NOT tripped | mostly held (L6 mild) |
| 4 | transport gate | **green** | **RED** — CKA leg fails (weak instrument; positive leg passes) | **prediction wrong** |
| 5 | Arm O | H_privileged (top-k beats mass-tail) | **inconclusive** (concentration confound); clean fact: top-64 = 77% mass | unresolved / concentration |
| 6 | Arm P geometric | overlap above null, modest (co-habitation) | **below null** at bite layers (near-orthogonal) | **prediction wrong** (separate) |
| 7 | Arm P causal | U_unt craters control beyond em | **null** (RF 0.95; not control-critical) | **prediction wrong** (H_separate) |
| 8 | law-instance (PG1-VL RF(k) shape) | graded, no compact floor | **confirmed** — distributed, effect grows with k, no low-rank floor | as predicted |
| 9 | Arm C (descriptive) | content decodes above random-k; PG1 twin same | **PG1 twin yes** (0.77 vs 0.50); π0.5 saturated (0.97 vs 0.96) | partial (twin confirms) |
| 10 | Arm G-reverse | control craters under native-S_vl beyond em | **null** at L0 and L14 (control ≠ VL-read) | **prediction wrong** (dissociated) |

Five of ten author predictions were wrong — the value of pre-registration: the "elegant unifying"
predictions (transport clean, S_action = U_unt, control reuses the VL-read) did not survive contact
with the data.

---

## Scope / IFF-bar read (predictive ∧ novel ∧ practical)

- **Predictive:** yes — origin=inherited predicts reuse recipes should locate/protect *pretrained*
  carriers, not treat the backbone as mere initialization.
- **Novel:** yes — names the origin (inherited, family-robust, early-layer L0, generically critical)
  and its relations (dissociated from both the VL computation and the conserved primitive `U_unt`);
  the flow-noise subspace-family property (Result 8) and the two-distinct-load-bearing-subspaces fact
  (Result 5) are new.
- **Practical:** NO — the read is distributed/high-dimensional (no low-rank handle) and its exact
  directions are flow-noise-unstable, so a cheap freeze-the-interface recipe does not open (the
  CTRLIFACE wall). Protection-based reuse would have to target a distributed, family-level object.

**→ DIAGNOSTIC / exploratory-strong.** A hypothesis-to-kill was killed (the controller does NOT run
inherited VL computation, and the read is not the conserved primitive); the origin (inherited generic
structure) is named with strong exploratory support but bounded by the transport-gate validity
failure. Successor: replace the CKA transport leg with the direct forward-effect test and run the
SEALED half (preserved here) for a confirmatory origin claim; π0-base replication named, not run.

## Threats realised / scope
- **Forward transport gate red (weak CKA instrument)** — the primary MDE became exploratory; the
  transport-free arms carry the confirmatory weight. Disclosed; the seal is intact for a successor.
- **VQA-RF mis-scaled** (dead-model floor is the correct one) — fixed in the exploratory read;
  rollout-RF unaffected.
- **Arm O confounded** by extreme spectral concentration + the flow-noise draw difference.
- **Rollout power low** (4 sealed tasks × 6 ep; wide CIs) — the qualitative bar (beats-null +
  preserved) applies per the frozen §8 row; the G-reverse and Arm-P nulls are clean (both arms and
  the em-null sit at RF ≈ 1).
- **π0.5-only** — π0-base replication is the named successor, not run.
- **Firewall** — Gemma-1 numbers only; the U_unt / conserved-core connections are same-lineage (PG1),
  not cross-generation.

## Figure registry (§10; each = a number + CI/null; DISCOVERY/CONFIRMATORY tag)
All at `s3://pg-lineage-769063704696/results/inherit_figs/out/` (PNG+PDF). Recompute from the arm
`metrics.json`; never transcribe.
| Fig | Claim | Source | Tag |
|---|---|---|---|
| F1 | R1/R2/R3 — transported S_action craters PG1 at L0 (both draws), flat at L14 | inherit_disc | EXPLORATORY |
| F1b | R1 — ppl collateral +29 vs em +3 (direction-specific) | inherit_disc | EXPLORATORY |
| F2 | R10a — transport gate red (CKA matched≈mismatched; positive passes) | inherit_controls | CONTROL |
| F3 | R7 — Arm O concentration (top-64 = 77% mass); tail confounded | inherit_rollout_op | inconclusive |
| F4 | R5/R6 — U_unt not control-critical; robot-write avoids U_unt; geo overlap < null | rollout_op + closeout | CONFIRMATORY+DIAG |
| F5 | R9 — PG1 twin S_action R² 0.77 > random 0.50 | inherit_probes | EXPLORATORY |
| F6 | R4 — G-reverse null at L0 & L14 (control ≠ VL-read) | inherit_svl(_L0) | CONFIRMATORY |

## Provenance
Artifacts: `results/inherit_{gate0,pi05_bank,controls,disc,rollout_op,svl,svl_L0,probes,closeout,figs}`.
Instrument shas in `results/inherit_dryrun/out/dryrun.json` (48/48 weight-free green). PG1 pinned at
`google/paligemma-3b-pt-224 @ 35e4f464` (the invariant_core-FUNC revision). Compute: ~9 self-terminating
AWS `pg` jobs (r7i CPU + g5/g6e L40S), zero idle.
