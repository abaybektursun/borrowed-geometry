# INHERIT — is the control read inherited? (origin · type · identity · content of S_action)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

## §0 Status + provenance

**Status:** ✅ **FROZEN** 2026-07-02 (tag `inherit-freeze-2026-07-02`, **UTC 2026-07-02T17:39:32Z**).
Phase-2 complete: reuse ledger verified line-by-line; weight-free §9.1 dry-run **48/48 green** (21
INHERIT + 27 CTRLIFACE, `inherit_core.py`/`inherit_pg1.py`/`_inherit_shared.py` shas in
`results/inherit_dryrun/out/dryrun.json`); §9.2 offline gate **green** (real bank + data + splits, all
arm bases incl. `saction_redraw`); Gate-0 **green** (eager ppl 22.4205 vs invcore 22.4258 Δ−0.005;
hooks inert+teeth; U_unt valid; VQA range 0.057 passes; power rule n=8192); π0.5 re-bank **green**
(full spectrum + top-σ + CKA items; reproducibility measured). The DESIGN + decision RULES + code +
all Freeze-resolutions below are what freeze locks; thresholds (τ_pos/δ_G/alignment bound) are
calibrated on control data at §9.4 (blind). Everything from here runs autonomously (Phases 3–5).
Author: research direction (this doc); execution: fully autonomous downstream (every fork pre-resolved).
**Lineage:** PaliGemma-1 → π0.5 (Gemma-**1**, `gemma-2b` family, **18L**, d=2048). The Gemma-1/Gemma-2
generation firewall applies: no number, axis, or chart in this study is shared with the PaliGemma-2
study; cross-lineage comparisons are verdict-labels only.
**Parents:** CTRLIFACE (`2026-07-01_control_interface_{spec,journal,result}.md`, branch
`science/ctrliface`, tag `ctrliface-freeze-2026-07-01`) — the instrument and the banked object;
invariant_core-FUNC + conserved-core (`2026-06-18/19_*`) — the conserved primitive `U_unt`;
N5a (`2026-06-18_n5a_libero_aws_probe.md`) — the rollout harness.
**Provenance rule (#6):** this document contains **no baseline numbers**. Every quantity it references
(CTRLIFACE's layer profile, invcore's ppl gate, intact scores) is **recomputed from its artifact at
freeze**; where a selection depends on a prior value, the selection *rule* is frozen here and the value
is read from the artifact, never from prose.
**Branch base:** the executor branches its own worktree from the `science/ctrliface` tip (the
instrument and artifact pointers live there). Never work on the shared main worktree.

---

## §1 The question, the unification, the hypotheses

### The one question

**Did the deployed controller inherit the backbone structure it reads, or build it?**

Definitions first. *S_action(k, L)* is the rank-k subspace of the residual stream entering backbone
layer L that the π0.5 action expert is most sensitive to — the top-k eigendirections of the
action-loss gradient Gram, estimated, causally validated, and **banked** by CTRLIFACE. CTRLIFACE
established (recompute from `results/ctrliface_confirm` at its tag): ablating S_action degrades robot
control monotonically in k while an energy-matched random subspace does nothing — the read is
direction-specific but not low-rank. What CTRLIFACE did not establish is *what S_action is*: where it
came from, what mathematical type it has, whether it is a structure we have already named, and what it
encodes. This program answers all four as one pre-registered pack, because all four are properties of
one already-banked object:

| lens | question | arm |
|---|---|---|
| **origin** | did pretraining/PG1 build these directions, or did robot-training? | **G** (the MDE) |
| **type** | is the read a privileged *subspace* or a graded *mass*? | **O** |
| **identity** | is it (partly) the conserved addressing primitive `U_unt`? | **P** |
| **content** | what scene variables do the directions carry? | **C** (descriptive) |

A fifth reading comes free: Arm G's dose-response on a *second* capability (PG1's vision-language
behavior) is an instance-test of the candidate law "function has an address in depth but no compact
basis in direction" — logged in the grid, no extra runs.

**Mission tie-in.** The program's question — what fine-tuning preserves, rewrites, creates, toward
principled reuse — reduces here to its sharpest operational form: *when a production system works, is
it running pretrained computation or fine-tuned computation?* H_inherited and H_constructed dictate
different reuse recipes; naming the origin and content of the control read is naming a structure that
currently has no name.

### The decision this informs (Phase-0 gate)

If **inherited**: the controller runs on pretraining-made structure → reuse/freezing recipes should
locate and protect *pretrained* carriers; "backbone value" = inherited computation. If **constructed**:
robot-training builds its own carriers → the backbone's value is initialization, and protection-based
recipes target the wrong object. Different verdicts → different next actions on both the research and
the recipe side. A null and a positive do not lead to the same action; the experiment is worth running.

### Hypothesis tree (Arm G, the spine; mutually exclusive)

- **H_inherited** — the S_action directions were already load-bearing in PaliGemma-1 *before any robot
  training*: ablating the identity-transported span in PG1 degrades PG1's own vision-language behavior
  beyond matched nulls, with dose-response.
- **H_constructed** — the directions are not load-bearing in PG1: transported ablation ≈ matched
  random at every (k, L), *and* the transport-validity gate is green. Robot-training built (or
  repurposed beyond recognition) the read.
- **H_stale-transport** (the boring one) — the identity map between π0.5's and PG1's activation
  coordinates is unsound at this layer (fine-tuning rotated the geometry): the transport gate fails,
  and Arm G's primary contrast is *unanswerable by this instrument* — a pre-specified pivot, not a
  failure to report around.

Secondary hypothesis pairs: **H_privileged vs H_spectral** (Arm O); **H_primitive-read vs H_separate**
(Arm P). Arm C is descriptive (no confirmatory verdict; #7).

### Falsification table

| hypothesis | killed by |
|---|---|
| H_inherited | transport gate green AND gap(em-random − S_action) CI brackets 0 at **all** pre-registered (k, L) on the sealed half |
| H_constructed | **any** sealed (k, L) with gap CI-lower > δ_G (under BH-FDR) |
| H_stale-transport | transported top-σ positive control craters PG1-VL AND the global-alignment check passes |
| H_privileged (O) | RF of the mass-matched tail basis ≈ RF of top-k at matched mass (CI overlap within ε) |
| H_spectral (O) | top-k craters beyond the mass-matched tail at matched mass (CI-lower > δ_O) |
| H_primitive-read (P) | overlap(S_action, U_unt) within the calibrated null band, OR U_unt causal cell ≤ its energy-matched null |
| H_separate (P) | overlap beyond the null band by the frozen margin AND U_unt causal cell beats its energy-matched null |

If no possible result could falsify H_inherited, the design is broken; the table above shows each
branch's killer, so it is not.

---

## §2 Estimand (primary = Arm G; ICH E9 five attributes + instrument)

- **Population.** Held-out PaliGemma-1 evaluation items: VQAv2 validation (primary; per-item) and COCO
  captions (secondary; corpus), streamed, content-hash-deduplicated, sha1-bucketed into a discovery
  half and a **sealed confirmation half**. Unit = item (VQA) / resampled image set (COCO).
- **Contrast.** PG1 forward with span(V_k) mean-ablated at the residual entering layer L — where V_k is
  the **frozen, loaded** π0.5 S_action bank (loading, never re-estimating, is what makes "the same
  directions" literal; the bank/load discipline is the B1 lesson) — versus (i) equal-k random
  orthonormal span, (ii) equal-k **energy-matched** random span (the decisive null), (iii) identity
  (k=0). Mean-ablation target h̄ is **PG1-native** (harvested on PG1 discovery items): only the *span*
  is transported; the replacement value belongs to the host model.
- **Variable.** Per-item VQAv2 soft-accuracy (primary); corpus CIDEr-D (secondary); blank-image
  wikitext perplexity (collateral — capability-specificity readout).
- **Intercurrent events.** Item-level generation failures → fail-loud, run aborts (no silent skips);
  dataset-stream interruptions → retry once, then halt-and-document.
- **Summary measure.** RF = (score_ablate − floor)/(score_intact − floor) with per-item bootstrap 95%
  CI; the headline is the **gap** RF(em-random) − RF(S_action) with CI, on the sealed half. Floor =
  scrambled-image score (measured, not assumed).

**Instrument identity (#13; every line re-verified against the tree at freeze).**
- *Gram / top-k / projector / energy-match / overlap math:* `infra/pg/ctrliface_core.py` (REUSED;
  27-test weight-free suite exists at `infra/pg/tests/test_ctrliface_core.py`).
- *π0.5-side hooks:* Gram capture via the `compute_layer_complete` monkeypatch
  (`infra/pg/ctrliface_pi05_hook.py`); rollout ablation via `forward_pre_hook` on `layers[L]`
  (`infra/pg/ctrliface_rollout*.py`) (REUSED).
- *PG1-side ablation:* thin `forward_pre_hook` adapter on HF `PaliGemmaForConditionalGeneration`
  `language_model.model.layers[L]` (NEW; same fp32 out′ = out − QQᵀ(out − h̄) contract as the core).
- *PG1 eval:* streaming loader / dedup / split / CIDEr-bootstrap patterns from
  `infra/pg/projector_ablation.py` (`load_eval_items`, `split_items`, `_cider_boot`) re-pointed at the
  PG1 processor (REUSED pattern, NEW glue).
- *ppl collateral:* the invariant_core-FUNC blank-image wikitext instrument, **eager attention
  mandatory** — sdpa mishandles the PaliGemma prefix-LM mask (wrong ppl); gate on reproducing the
  frozen base-ppl value from the invcore artifact (recompute, don't quote). Text-token location uses
  exact token-block match (the processor appends a trailing newline; the text is not the tail).
- *Rollout cells (Arms O/P):* the N5a/CTRLIFACE lerobot eval harness (REUSED).
- *Alignment keys:* content-hash per eval item; (task_id, episode_seed) per rollout episode.
- *Compartment gate:* `infra/pg/pi0_port.py::remap_backbone_lm` + `assert_18x7` (REUSED) — no
  action-expert key ever enters a backbone tensor set.

Secondary estimands (compact): **O** — RF of π0.5 rollout success under basis families
{top-k, mass-matched low-σ tail, mid-band} as a function of captured Gram mass m; cluster-by-task
bootstrap. **P-geометric** — principal-angle overlap(S_action(L), U_unt(L)) vs a matched-random null
*band calibrated to have rejection room* (the CTRLIFACE Axis-2 lesson: a k/d-scale point-null is
nearly unfalsifiable in favor of separation — the rule must state the margin in units of the null
band's spread). **P-causal** — π0.5 rollout success under U_unt q/k-input ablation vs its
energy-matched random null (the invcore-FUNC contrast, transported to the control readout).
**C** — held-out-episode R² of linear probes for scene variables (object pose, gripper/joint state)
on S_action-projected activations vs equal-k random projections, in π0.5 *and* (transported) in PG1.

---

## §3 Design — arms and what each adds

- **Arm G (the MDE — the spine).** Load frozen V(k, L) from the CTRLIFACE bank; ablate in PG1;
  dose-response over the frozen k-grid at the pre-registered layers; primary VQA readout; em-random
  decisive null; sealed-half confirmation. *Adds: the origin verdict — the diamond.*
  - **Layer selection rule (frozen; values read from the artifact at freeze):** the two
    strongest-bite layers in CTRLIFACE's confirmed depth profile (by point RF at the profile's k) as
    PRIMARY and SECONDARY; the two flattest layers (RF ≈ 1) as **negative anchors** — any PG1 crater
    at a no-bite anchor trips the artifact alarm (halt-and-document). k-grid: reuse CTRLIFACE's frozen
    grid verbatim.
  - **Transport-validity gate (pre-condition for reading G at all):** (i) *positive control* — the
    top-σ activation-covariance subspace estimated on π0.5, identity-transported, must crater PG1-VL
    (general criticality transports; verdict-level precedent: top-σ criticality on both lineages);
    (ii) *global alignment* — CKA / principal-angle agreement between PG1 and π0.5 residual
    activation covariances at the tested layers, on identical image+text inputs, must clear a bound
    calibrated on control data at freeze. Gate red → H_stale-transport branch: report, then run only
    the reverse arm (below), which needs no backward transport.
  - **Arm G-reverse (secondary, corroborative; budget-gated).** Estimate S_vl natively on PG1 (VL-loss
    gradient Gram — the ctrliface_stext machinery with the VL loss), ablate its span in π0.5
    **rollouts**: does control depend on directions that were VL-load-bearing *before* robot training?
    A positive makes the inheritance claim bidirectional and names *which* computation was inherited.
    Pre-specified skip rule: if the rollout budget is exhausted by Arms O/P, skip and disclose.
  - **Collateral (capability-specificity):** PG1 blank-image wikitext ppl under the same ablations —
    distinguishes "S_action carries VL-specific computation" (VQA craters, ppl mild) from "S_action is
    generically critical in PG1" (both crater). Interpretation row, not a verdict row.
- **Arm O (type).** π0.5 rollout RF under a mass-matched low-σ-tail basis (as many trailing Gram
  directions as needed to match top-k's captured mass — the projector rank is unbounded below d) and a
  mid-band basis, versus the banked top-k results. *Adds: the ontology — privileged directions vs
  graded mass; fixes the honest language for every other claim in the pack.*
- **Arm P (identity).** (geo) Overlap of S_action(L) with U_unt(L) against a calibrated null band;
  (causal) U_unt q/k-input ablation during π0.5 rollout vs its energy-matched null. *Adds: whether the
  structure every fine-tune preserves is the structure the deployed controller needs — the
  cross-workstream unification, entering as a hypothesis-to-kill.* (H_primitive-read requires BOTH
  legs; the TRAINSCAFFOLD lesson binds: a generic-criticality crater alone proves nothing specific.)
- **Arm C (content; descriptive).** Linear probes for scene variables on S_action components vs
  equal-k random, held-out-episode split, in π0.5 and transported-in-PG1. *Adds: the content name; the
  PG1 twin corroborates inheritance mechanistically if the same content pre-exists in the same
  directions.* Exploratory label throughout (#7); no confirmatory weight.

**The MDE, in one sentence:** *load the frozen π0.5 S_action bank, delete its span from PaliGemma-1's
forward at the primary layer, and read PG1's VQA accuracy against an energy-matched random deletion —
crater ⇒ inherited; flat with a green transport gate ⇒ constructed.* One GPU, eval-only, decisive
either way. Everything else is corroboration on the same banked object.

---

## §4 Data

- **PG1 evals (Arm G).** VQAv2 validation + COCO captions via the established streaming loaders;
  content-hash dedup; fixed n per task (set at freeze from a feasibility probe on the discovery half;
  the *rule*: large enough that the identity-vs-floor CI width < the smallest gap of interest,
  computed on control data). sha1-bucket split: discovery half (tuning, h̄ harvest, threshold
  calibration) / **sealed confirmation half** (one pass, promoted tests only). The analyst-executor
  never computes S_action contrasts on the confirmation half before the freeze-ordered unblind step.
- **Rollout data (Arms O/P, G-reverse).** LIBERO suites under the N5a harness; reuse CTRLIFACE's
  frozen suite split (its controls calibrated on spatial+object; sealed on goal+libero_10) — same
  instrument, same firewall, stated rather than re-derived.
- **Probe data (Arm C).** Cached activations captured during rollout episodes (capture-only hooks);
  episode-level train/held-out split for probes (no episode appears on both sides).
- **Gram provenance.** V banks: π0.5 S_action from the CTRLIFACE S3 artifacts (verify existence,
  shapes, and layer/k coverage at Gate-0; if a needed (k, L) cell is absent from the bank, re-estimate
  ON THE π0.5 SIDE ONLY with the frozen CTRLIFACE job and bank it — never estimate anything on PG1
  data for Arm G). U_unt basis from the invariant_core artifact set (locate at freeze; it is
  weight-anchored and identical across the lineage by construction — no transport question).
- **Contamination.** Discovery/confirmation split enforced by `enforce_split`; the promoted set is
  fixed before the sealed pass; forward-condition parity within each contrast (same prompts, same
  precision, same attention implementation).

---

## §5 Controls (each gates a specific claim)

| control | construction | gates |
|---|---|---|
| positive — transported top-σ | π0.5 activation-covariance top subspace → PG1, ablate | the transport itself (H_stale discriminator) |
| positive — native | PG1's own top-σ activation subspace, ablate | PG1 harness has teeth independent of transport |
| null — equal-k random | QR of seeded Gaussian, per (k, L) | artifact gate (any rank-k removal) |
| null — equal-energy random | random span scaled to remove equal residual variance | **decisive null** for direction-specificity |
| shuffle | S_action basis rolled across layers | structure, not generic removal |
| identity | k = 0 | harness inert (RF ≈ 1) |
| negative anchors | CTRLIFACE no-bite layers, transported | artifact tripwire: must stay ≈ 1 in PG1 |
| floor | scrambled-image PG1 score | RF denominator, measured |
| seed | ≥ 3 null draws; ≥ 3 rollout seeds (O/P cells) | effect exceeds draw/rollout noise |
| ppl wiring | reproduce invcore base-ppl on eager forward | the collateral instrument is wired (sdpa trap) |

---

## §6 Metrics + frozen decision rules

All thresholds are calibrated on **control data** (identity, randoms, positives, discovery half) and
frozen before any sealed or S_action-in-PG1 cell is computed. The calibration recipe (frozen now;
values filled at freeze): τ_pos from the native-positive crater; δ_G = (RF_null − RF_pos)/3 in the
CTRLIFACE convention; the transport-alignment bound from the distribution of CKA over control layers;
the P-overlap margin in units of the null band's spread (≥ its p95 + one spread-width).

- **Transport gate:** green iff transported-top-σ RF ≤ τ_pos AND alignment ≥ bound. Red → pivot
  (report H_stale row; execute G-reverse only).
- **H_inherited** iff on the sealed half, at any pre-registered (k, L) in the promoted set:
  gap(em-random − S_action) CI-lower > δ_G under BH-FDR, with RF monotone non-increasing in k at that
  layer. **H_constructed** iff gate green and no promoted cell clears. Report the full RF(k) curves
  regardless (all-sweep-points, all-component-curves figure discipline).
- **Arm O:** H_privileged iff RF(top-k) craters below RF(mass-matched tail) with gap CI-lower > δ_O at
  matched mass; H_spectral iff the (RF, mass) points of all basis families collapse (CIs overlapping a
  single monotone fit). Either verdict is a positive structural fact; both are reported with the same
  register.
- **Arm P:** H_primitive-read iff BOTH the geometric leg (overlap beyond the calibrated band by the
  frozen margin) AND the causal leg (U_unt cell beats its energy-matched null, CI-lower > δ_P) land;
  otherwise H_separate with the sub-label (geometric-only / causal-only / neither).
- **Law-instance row (free):** the sealed PG1 RF(k) shape at the primary layer — "compact basis"
  (some small k floors PG1-VL) vs "graded, no floor" — logged as a measurement, no threshold.
- No rule is reinterpreted after unblinding; a wrong rule is reported alongside both readings and
  re-frozen explicitly if a successor needs it.

## §7 Statistical analysis plan

Per-item bootstrap CIs for every PG1 eval number (n in the thousands: the diamond arm has real power —
a deliberate contrast to rollout-limited cells); cluster-by-task bootstrap for rollout cells; corpus
CIDEr by image resampling. Multiplicity: the promoted sealed set is fixed at freeze — {G-primary
(k\*, L-primary), G-secondary (L-secondary), O, P-causal} — BH-FDR across it; everything else is
labeled exploratory. Stability: 3 null draws (report the band, not the best); both eval tasks must
agree in sign for a "robust" adverb to appear anywhere. Effect sizes always against the achievable
null, never zero.

## §8 Threats-to-validity budget

| threat | effect | mitigation / disclosure |
|---|---|---|
| stale transport | false H_constructed | the gate + tripwire; red → pivot, disclosed |
| generic criticality (S_action ≈ top-σ) | false H_inherited | em-random decisive null; report overlap(S_action, top-σ); ppl collateral separates VL-specific from general |
| PG1 eval range | no room to crater | intact ≫ floor gate at Gate-0; two tasks; per-item power rule in §4. **MEASURED (Gate-0): VQA range THIN — intact 0.551 vs scrambled floor 0.493 (0.057, passes >0.05 barely); the scrambled floor keeps VQAv2's language prior. Adequately powered for a DECISIVE crater (n=8192, 2.8σ) but not subtle effects; COCO carries the power (CIDEr range 0.125, ~2×). VQA kept as pre-registered primary; COCO + sign-agreement (§7) cover it.** |
| S_action flow-noise stochasticity | "the same directions" ill-defined; k-cut arbitrariness; asymmetric verdict scope | **MEASURED (pi05_bank v2): π0.5's flow-matching loss samples timestep+noise unseeded → the activation-grad Gram is STOCHASTIC. Frozen-bank vs re-estimate mean overlap: top-1 0.124, top-16 (=k*) 0.361, top-128 0.461 (all ≫ the k/2048 random floor → a real subspace FAMILY, but far from a canonical basis).** The frozen bank is a CTRLIFACE-*causally-validated* instance → Arm G (is THIS instance inherited?) is well-posed. **Asymmetry: a positive (transported directions crater PG1) is draw-robust; a null is weaker (could be draw-specific) → H_constructed is scoped accordingly.** Mitigations: (a) the **`saction_redraw` robustness arm** transports an INDEPENDENT 2nd draw into PG1 — both-crater ⇒ inheritance is a property of the family (exploratory, added pre-freeze); (b) Arm O reads at the mass/subspace level (the robust hedge); (c) reproducibility reported as a first-class number. |
| CTRLIFACE em-null under-ranked (inherited-instrument audit) | inflates the parent's gap-vs-em-null qualification | **MEASURED (Gate-0): CTRLIFACE's k*=16 energy-matched null used rank r_e=6 vs an honest same-rows ~44 (E over 6 batches ÷ trace over 48).** Weakens the parent's "beats em-null" qualification, NOT H_distributed (a stronger null cannot create a low-rank floor). INHERIT computes E and tr over the SAME rows (`em_rank_inputs`); disclosure filed for the CTRLIFACE result. |
| h̄ mis-target | transport confound via replacement value | frozen rule: span transported, h̄ host-native — dry-run-tested |
| rollout power (O/P) | wide CIs | qualitative bar (monotone + beats null), CTRLIFACE-scale episodes; widen only by pre-specified budget rule |
| sdpa forward | wrong ppl collateral | eager mandatory + reproduce-known-ppl gate |
| probe circularity (C) | inflated R² | held-out-episode split; equal-k random null bands |
| π0.5-only scope | inheritance claim bounded | scoped claim; π0-base replication named as the successor, not run here |
| firewall | cross-generation leakage | Gemma-1 numbers only; Gemma-2 references verdict-level labels |

## §9 Blind protocol + runbook (strict order; autonomous)

0. **Gate-0 (wiring + provenance).** Verify at the tree/artifacts: CTRLIFACE V-bank exists with the
   needed (k, L) coverage (shapes asserted); U_unt basis located; PG1 checkpoint loads under the
   compartment gate; eager-ppl reproduces the invcore gate value; intact PG1 VQA/CIDEr ≫ scrambled
   floor; reuse ledger re-grepped line-by-line. Any missing surface = spec defect: fix before freeze,
   never improvise mid-run.
1. **Weight-free dry-run.** Tiny-tensor tests: transported-projector math (span from bank, host h̄),
   energy-matching, mass-matched-tail construction, overlap + null-band calibration, split
   enforcement. Seconds, CPU, no weights. Extends the existing 27-test core suite.
2. **Offline gate.** Full pipeline minus model forward (real data, real tokenizers, real banks) runs
   end-to-end locally before any GPU spend.
3. **FREEZE.** Tag + SHA + UTC; ledger and dry-run green; thresholds' calibration *recipes* locked.
4. **PG1 controls (blind).** Identity, randoms, em-randoms, native + transported positives, negative
   anchors, floor, ppl gate — discovery half. Calibrate and freeze τ/δ/bounds from these only.
5. **Discovery.** S_action-in-PG1 sweep on the discovery half; promote the fixed sealed set; log
   predictions in the journal (they are pre-filled in §11; the executor re-affirms or amends them
   *before* step 6, timestamped).
6. **Sealed unblind (once).** Promoted cells on the confirmation half; BH-FDR; fill the grid 1:1.
7. **π0.5 cells.** Arm O mass-matched rollouts; Arm P causal cell; Arm G-reverse if budget remains
   (skip rule: O and P complete first; remaining rollout budget below one full cell → skip + disclose).
8. **Arm C probes** on cached activations; PG1 twin.
9. **Result doc**: numbered quotable Results, caveats after claims, nulls in the same register;
   figures regenerated post-critic if any verdict moves; RESEARCH_INDEX + both READMEs updated (they
   drift — update both).

Pivots are pre-specified (gate red → G-reverse only; range failure → the other eval task; harness
block → recover or halt-and-document in the journal). The journal is live from day one, appended at
every milestone, never backfilled.

## §10 Artifacts, figures

`results/inherit_{gate0,controls,disc,confirm,rollout_o,rollout_p,probes,figs}`; `metrics.json` +
`controls.json` + per-item parquet per stage; append-only `events.jsonl`; artifact registry (every
figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag); realized GPU-h logged per stage.
Figure suite (each backed by number + CI + null; full-sweep discipline — every swept point, every
component curve): **F1** the genesis headline — PG1 RF(k) at the primary layer: S_action vs em-random
vs random vs identity vs positives, CI bands, null overlaid; **F2** the same at all four layers (bite
+ anchors); **F3** Arm O — RF vs captured mass, all basis families on one axis; **F4** Arm P — overlap
vs null band + the causal cell; **F5** Arm C — probe R² profiles vs equal-k null bands (π0.5 and PG1
twin); **F6** transport-gate panel (CKA + positive-control transport). PNG + PDF, colourblind-safe,
provenance footers.

## §11 Pre-registered prediction grid (author's blind predictions; executor re-affirms before unblind)

| # | quantity | author's pre-registered prediction | sealed result | verdict |
|---|---|---|---|---|
| 1 | Arm G primary (L-primary) | **H_inherited** — crater beyond em-random, attenuated relative to the π0.5 bite | — | — |
| 2 | Arm G secondary (L0-analog) | inherited (addressing-adjacent structure predates the robot) | — | — |
| 3 | negative anchors | RF ≈ 1 (tripwire silent) | — | — |
| 4 | transport gate | green (top-σ transports; alignment high) | — | — |
| 5 | Arm O | **H_privileged** — top-k beats mass-matched tail at matched mass | — | — |
| 6 | Arm P geometric | overlap above the null band but modest (co-habitation, not identity) | — | — |
| 7 | Arm P causal | U_unt q/k cell craters control beyond its energy-matched null | — | — |
| 8 | law-instance (PG1-VL RF(k) shape) | graded, no compact floor — a second instance of the no-compact-basis pattern | — | — |
| 9 | Arm C (descriptive) | spatial/object variables decode above the random-k band in S_action; the PG1 twin shows the same content pre-existing | — | — |
| 10 | Arm G-reverse (if run) | control craters under native-S_vl ablation beyond em-random (bidirectional inheritance) | — | — |

Filled 1:1 at unblind, whatever lands; a null in any row is a finding in the same register as a
positive.

## §12 Compute budget + references

Eval-only Arm G: single-GPU (H100 first, L40S fallback per project conventions), a few GPU-h across
Gate-0 + controls + discovery + sealed. Rollout cells (O, P, G-reverse): CTRLIFACE-confirm scale per
cell; the skip rule in §9 bounds the total. Probes: < 1 GPU-h + CPU. All jobs ephemeral,
self-terminating, zero-idle via the `pg` launcher; offline gate before any GPU. **References are
internal and claim-level-verifiable at their tags:** CTRLIFACE spec/journal/result; invariant_core-FUNC
result (U_unt, ppl instrument, eager gate); conserved-core result (the addressing label);
TRAINSCAFFOLD journal (the generic-criticality lesson, verdict-level across the firewall); N5a probe;
`pi0_port.py`. No external citations enter any doc of this study without the claim-level cite-verify
gate.

---

## Freeze checklist (executor completes, then tags)

- [x] Reuse ledger re-grepped line-by-line (journal entry 1): all REUSED surfaces present; NEW items
      (PG1 pre-hook adapter, bank loader, S_vl Gram, mass-matched-tail builder, probe kit) built.
- [x] CTRLIFACE V-bank located on S3; shapes + k-grid coverage asserted; the full-spectrum + top-σ +
      CKA-items gap re-banked π0.5-side (`inherit_pi05_bank`, green).
- [x] Weight-free dry-run green (48/48); offline gate green (with the `saction_redraw` arm).
- [x] Calibration recipes (not values) frozen (§ Freeze-resolutions #7); split enforced (sha1);
      journal opened with this doc as entry one; live since.
- [x] **Tag `inherit-freeze-2026-07-02`; SHA recorded at tag; UTC 2026-07-02T17:39:32Z**; §9 executes
      in order, autonomously.

---

## Freeze resolutions + substrate as-built (2026-07-02, PRE-FREEZE; executor)

Every under-specified fork in the doc above is resolved HERE, before any contrast, so the
autonomous run never improvises. Rules only — values still come from artifacts at execution.

1. **Selection resolved (rule §3, values from artifacts).** Depth profile at k*=16 from
   `results/ctrliface_confirm/out/metrics.json` @ `ctrliface-freeze-2026-07-01` → **PRIMARY = L0,
   SECONDARY = L14** (two lowest point-RF); **negative anchors = L6, L15** (two smallest |RF−1|).
   k\* = 16 (`controls.json`); k-grid = {1,4,16,64,128} (the confirm artifact's swept k). The §11
   row-2 parenthetical ("L0-analog" as secondary) was the author's guess; the frozen rule wins.
   Resolution is mechanical: `inherit_core.promote_layers` (unit-tested).
2. **Intervention position scope.** PG1 ablation fires on EVERY position (prefill + each decode
   step) — the KV-cache-consistent transport of CTRLIFACE's `n_prefix=None` contract; identical
   scope for every arm and null (parity). Hook = `forward_pre_hook(with_kwargs=True)` on
   `decoder layers[L]` (residual ENTERING L, the bank's contract), kwarg-robust.
3. **sha1 split (ledger catch).** `projector_ablation.split_items` is seeded-rng, NOT sha1 as §4
   states → NEW `inherit_core.sha1_split`: sealed iff `int(sha1(content_hash),16)` is odd; routed
   through `enforce_split`. Content-stable under re-streaming/re-ordering.
4. **Energy-matched null, same-rows rule.** `E_target` AND `tr(C)` are computed over the SAME
   captured PG1 rows (`_inherit_shared.em_rank_inputs`); mixing sample sizes biases the implied
   rank r_e = round(E·d/tr) by the row-count ratio. (Noted: `ctrliface_confirm.py` mixed a 6-batch
   X with the 48-batch bank trace — a real instrument bias there, direction: em-rank too small;
   CTRLIFACE's verdict is insulated because every random arm sat at RF ≈ 1 at every k, but INHERIT
   does not inherit the bug. Disclosed in the journal + audit.)
5. **Arm O builders.** Mass-matched tail = smallest TRAILING block of the descending full spectrum
   with mass ≥ top-k's (`mass_matched_tail`); mid-band = contiguous block grown symmetrically
   around index d//2 to the same mass (`mass_matched_mid`); both fail-loud when infeasible.
   Requires the full-spectrum π0.5 re-bank (§4 rule): `inherit_pi05_bank.py`, which also
   provenance-gates the re-estimated top-128 against the frozen bank (per-layer overlap > 0.98).
6. **Transport gate, concrete.** (i) positive: transported π0.5 activation-covariance top-σ
   (k=128, the bank job) must crater PG1-VQA to RF ≤ τ_pos; native top-σ (k=128) calibrates
   τ_pos. (ii) alignment: linear CKA on per-item PREFIX-MEAN-POOLED residuals over the banked
   (image, task) items replayed through PG1 (alignment key = bank row); null = all mismatched-layer
   pairs of the 18×18 CKA matrix; bound = null p95 (`alignment_bound`); gate needs BOTH bite
   layers ≥ bound. Gate green iff (i) AND (ii).
7. **Calibration formulas (CTRLIFACE convention, from PG1 control data only):**
   τ_pos = min(0.5, RF_native-top-σ + 0.10); τ_high = max(0.5, RF_em-random-min − 0.10);
   δ_G = max(0.15, (RF_em-random-min − RF_native-top-σ)/3). Anchor tripwire: an anchor cell trips
   iff its RF CI-hi < τ_high (mechanical; a trip = halt-and-document, incl. the possibility it is
   real PG1-specific criticality — the em-random comparison at the anchor disambiguates in the
   write-up, never silently).
8. **Power rule instantiated.** n per task = smallest n with 1.96·sd(intact)/√n <
   0.05·(intact − floor), clamped to [2048, 8192] (`choose_n_items`), inputs from the Gate-0
   discovery-half probe (n=256). Frozen at Gate-0, recorded in gate0.json.
9. **Arm P-geo frame.** U_unt lives in the post-RMSNorm q/k-input coordinates; S_action in the
   pre-norm residual. PRIMARY overlap uses the RMSNorm pullback `orthonormalize(diag(1+γ)^{-1}U)`
   (`rmsnorm_pullback`); the raw-frame overlap is the pre-registered robustness leg. Both against
   the calibrated null band; margin = p95 + one spread (σ) of the band (`beyond_band`).
10. **U_unt provenance.** Derived from the banked `invcore_full2/out/scratch` fp16 q_proj ΔWs
    (24 FTs × 18 L) via the FUNC consensus rule (`consensus_gram` + `bottom_eigvecs`); fp16-scratch
    vs fp32-repo precision difference DISCLOSED; Gate-0 validates orthonormality + near-zero bottom
    band. π0.5-side causal use additionally gets the free weight-side check (did robot training
    write into U_unt? — ‖Δq_proj·U_unt‖/‖Δq_proj‖ vs random-subspace null) before the rollout cell.
11. **ppl gate tolerance** |Δppl| ≤ 0.5 vs the invcore_func.json baseline (same windows/instrument;
    conserved-core reproduced it exactly, so 0.5 is generous but decisive vs the +49 effect scale).
12. **Multiplicity mechanics.** Per promoted cell a one-sided bootstrap p for gap > δ_G
    (`boot_p_gt`, add-one smoothed); the sealed-confirm job reports the conservative p×4 bound;
    exact BH across {G-primary, G-secondary, O, P-causal} recomputed at closeout (`bh_adjust`).
13. **Sealed-set floor.** RF on the sealed half uses the FROZEN controls floor (the sealed floor is
    measured and reported, not substituted — no post-unblind rule material).
14. **Scoped NEW jobs not yet built (post-freeze builds, CTRLIFACE precedent; decision rules above
    are complete without them):** `inherit_svl.py` (S_vl Gram via `inherit_pg1.accumulate_gram_pre`
    — input-residual, unit-tested), `inherit_rollout_op.py` (Arm O/P rollout cells; new basis kinds
    {tail_mass, mid_band, uunt_qk, svl} wrapping the CTRLIFACE rollout binding), `inherit_probes.py`
    (Arm C ridge kit `ridge_r2`; probe targets = obs.state 8-dim guaranteed; object pose only if the
    LIBERO env exposes it — pinned at the rollout Gate, else descoped + disclosed), `inherit_figs.py`.
15. **Substrate modules (all py_compiled; weight-free suite green required for the tag):**
    `infra/pg/inherit_core.py`, `infra/pg/inherit_pg1.py`, `infra/pg/tests/test_inherit_core.py`
    (extends the 27-test CTRLIFACE suite), `infra/aws_pg/jobs/{_inherit_shared,inherit_dryrun,
    inherit_offline_gate,inherit_gate0,inherit_pi05_bank,inherit_controls,inherit_disc,
    inherit_confirm}.py`.
