# TESSERA — program pre-registration: the missing probe families, pointed at the lineage itself

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **The defect being fixed.** The map (MAP.md, complete at pending=0) is uniform on *behavior* and
> *weight censuses* but its deepest instruments — the crosscoder feature comparison (PG2's W4/W9),
> full diff-SVD spectral geometry, and the July mechanism arc (curvature footprints, necessary-rank
> n\*, stiff/energy bases, the invariant core) — were only ever pointed at the **24 task fine-tunes**,
> never at the lineage flagships (`gemma-2b → PG1`, `PG1 → π0`, `PG1 → π0.5`). That happened
> bottom-up (the FT family had the banks and the statistical n) and nobody circled back. TESSERA is
> the circle-back: three new probe families added to the map's PROBES table and run under the map's
> discipline — Tier-1 uniform where cheap, frozen selection where expensive, predictions sealed
> before measurement. It also carries the program's sharpest live question: **PLENUM found survival
> unpredicted by recipe, ‖ΔW‖, and similarity — but the one predictor family QUORUM actually
> validated (the curvature footprint, ρ=0.654 FDR on n\*) was not in PLENUM's frozen set. K1 tests
> it against PLENUM's banked survival labels.**

## 0. Status & provenance

- **Type:** program pre-registration (confirmatory where sealed; census where marked). **NOT YET FROZEN.**
- **Freeze mechanics:** branch `science/tessera` from `main` @ `47a299b` (the PLENUM merge, PR #106);
  worktree `../ntm-frozen-gemma-tessera` (symlink `.pgvenv`); tags `tessera-freeze-<arm>-<date>` +
  spec sha256 + UTC; ledger (§13) re-verified at freeze. `HF_HUB_DISABLE_XET=1`; `hf_online_setup()`
  before transformers; CPU jobs default 2xlarge (Standard quota 16 vCPU); GPU g6e.2xlarge default,
  p5 H100 for training-class jobs.
- **Freeze-BLOCKING checklist (before any TESSERA measurement):**
  1. **Close the PLENUM U3 residual** from banked data — see **amendment A1 (§15)**: this is one CPU
     job (`infra/aws_pg/jobs/tessera_u3.py`, 0 GPU-h), not a zero-compute census read. Each banked
     film checkpoint is differenced against its own unit's earliest checkpoint, split into the VLM
     and expert compartments, under five rules frozen in that module's docstring — two of them VOID
     branches, checked BEFORE the finding branch. Whatever it returns, the PLENUM result's §4.3
     "statement about the budget" sentence is amended to match. TESSERA's Arm-K interpretations of
     VLA writes assume this adjudication is on record.
  2. Crosscoder port preflight P1 (§5) green on synthetic data.
- **Parents (verdicts only — recompute from artifacts):** PLENUM (`2026-07-28_plenum_result.md` on
  main: the 72 banked survival labels in `plenum_agg_fc`; the three dead predictors and their frozen
  fit pipeline. **Amendment A3:** the format/capability dissociation is *not* carried forward — §4.1e
  is RETRACTED in the parent ("DO NOT CITE EITHER AS WRITTEN") and the dissociation is withdrawn.
  What TESSERA inherits is the surviving statement: grounding format-compliance is trivially
  predictable, and nothing else about faculty survival is predictable from recipe membership, ‖ΔW‖,
  or task similarity, on either readout) · QUORUM
  (`quorum_core`, n\* instrument + the curvature-footprint correlation; positive control = planted
  rank-1) · SPECTER (`specter_core`, GGN operator; bf16 FD floor → **fp32 certify**) · CARRY (banked
  24 PG1 ΔW; stiff projection) · RATION/CLEAVE (Q⊥energy; low-rank Q non-reproducible — R1 bounds
  every map arm here) · invariant_core (`_consensus_gram*`, the untouched q/k core over the 24 FTs)
  · PG2 W4/W9 crosscoder (**verdict-level only**: no-new-features; code `delta_crosscoder.py` +
  `modal_pg_w4_crosscoder.py` as the port source) · LACUNA/PLENUM shell + battery (`lacuna_core`,
  `lacuna_shell`, the re-shell, Δ_perception, forced-choice readout).
- **Baseline discipline:** every number recomputed from its artifact; base-ppl anchor digit-exact on
  every load; **base-matrix control mandatory on every spectral/band statistic** (two unfailable
  nulls were caught in this lineage; none ships without the control that could fail it).
- **Firewall:** Gemma-1 numbers only; PG2 crosscoder results enter as verdicts, never thresholds.
- **Objects:** all ΔW here are **raw-ΔW** (never compared to install-gradient objects). Crosscoder
  features are pair-scoped (a feature exists relative to its trained pair; no cross-pair feature
  identity is ever asserted).

## 1. Questions, decisions, hypotheses

### 1.1 The three probe families and the cells they add

| arm | probe family (new PROBES rows) | units covered | tier |
|---|---|---|---|
| **S** | diff-SVD spectra + cross-hop subspace geometry + invariant-core extension | **ALL units** (26 hop-children + install hop + U3c) | Tier-1 census + 2 confirmatory tests |
| **X** | crosscoder features (paired dictionary) | 3 lineage pairs + 2 FT pairs (frozen rule) | rule-selected |
| **K** | curvature footprint · necessary-rank n\* · stiff/energy census | 24 FTs (K1) + π0/π0.5 (K2/K4) + retained capabilities (K3) | K1 = MDE; rest rule-selected |

### 1.2 The decisions

- **K1** decides whether the strongest validated geometric predictor explains survival where recipe,
  ‖ΔW‖, and similarity failed. If yes: the program's first cheap **pre-training triage signal** — the
  practical-leg candidate. If no: the unpredictability result upgrades to "not even curvature," and
  the storage-idiosyncrasy reading (QUORUM's n\* continuum: every capability stores differently)
  becomes the working account of *why* nothing predicts.
- **X** decides, at feature grain, what π0's behavioral floor *is*: features **erased** (storage
  loss) vs **present-but-unread** (read loss). This is the strongest remaining test of the boundary
  theory on this lineage — the theory (summaries preserved / computation rewritten) predicts
  present-but-unread; erasure would wound it where it has been safest.
- **S** decides whether the universally-untouched q/k core (24 FTs) **survives the VLA writes** —
  the cheapest possible surprising observation left in weight space — and gives the lineage its
  basic spectral atlas (the "diff SVD" layer every future weight claim will cite).

### 1.3 Competing hypotheses + falsification

**K1 — curvature footprint → survival** (footprint(u,f) = fraction of unit-u's write energy inside
faculty-f's top-curvature subspace at PG1; registered direction: **more overlap ⇒ death**):

| id | hypothesis | killed by |
|---|---|---|
| **H_curvature-destroys** | writes that land in a faculty's curvature subspace destroy it | ΔLOO(footprint) CI includes 0 under the frozen PLENUM fit pipeline |
| **H_curvature-protects** (opposite sign, registered as the alternative) | curvature-aligned writes *spare* (they encode the faculty's own supervision) | same CI test, opposite sign; both dead if CI spans 0 |
| **H_nothing-still** | survival is idiosyncratic; the fourth family dies too | a CI excluding 0 in either direction |

**X — features across the lineage:**

| id | hypothesis | killed by |
|---|---|---|
| **H_no-new-features (install)** | PG1 adds no features over gemma-2b beyond the null (PG2 verdict replicates) | emergent fraction above the identity-pair null band |
| **H_present-unread (π0)** | PG1's mm features persist in π0; the readout died, not the store | π0-side feature survival below the frozen floor (features gone ⇒ erasure, boundary theory wounded) |
| **H_read-intact (π0.5)** | π0.5's retained VQA rides PG1's features (preserved-and-read) | π0.5 feature survival at floor while behavior is retained (would imply new features carry it — reportable surprise) |
| **H_instrument-VOID** | the harvest/training gates fail (π0's stream is gibberish-adjacent) | gates pass |

**S — spectra + the core:**

| id | hypothesis | killed by |
|---|---|---|
| **H_core-survives** | the untouched q/k core persists when π0/π0.5 join the consensus (26 units) | consensus overlap with VLA included collapses to the matched-rotation null band |
| **H_hop-disjoint** | the VLA writes occupy subspaces ≈ Haar-disjoint from the install write and from the FT family | cross-hop principal-angle overlap beyond the Haar null (writes SHARE a channel — reportable structure) |

**K3 — storage of the retained capability:** H_compact vs H_redundant for n\*(π0.5-VQA) and
n\*(PG1-VQA) — adjudicated by the QUORUM instrument's own frozen rules (positive control: planted
rank-1 must read n\*≈1–2, else the readout is VOID); the QUORUM footprint→n\* law scores one sealed
out-of-family prediction per capability.

## 2. Estimands (five attributes + instrument, per arm)

**S.** *Population:* every unit's ΔW per component (LM q/k/v/o/mlp, vision, projector, embedding) +
the install hop + π0.5−π0 adjacency. *Contrast:* spectra; srank **with base-matrix control**; top-k
principal angles across hop pairs vs Haar; consensus bottom-k Gram over 26 units vs analytic
matched-rotation null (invariant_core instrument REUSED, roster extended). *Variable/summary:*
per-matrix profiles; median + bootstrap CI over matrices; consensus z. *Intercurrent:* missing
component keys → cell impossible (recorded). *Instrument:* `_consensus_gram*` (invariant_core),
w12 analytic null, plain torch SVD; CPU r7i-2xlarge + one g6e job.

**X.** *Population:* paired residual activations at two sites (L9, L14) harvested under the LACUNA
shell forwards — pairs: (gemma-2b, PG1) text-shell; (PG1, π0.5) mm; (PG1, π0) mm; two FT pairs
(frozen rule: the max- and min-mean-survival units per `plenum_agg_fc`); harvest items = the frozen
LACUNA manifests (discovery half only, so behavioral confirmation stays unseen by any instrument).
*Contrast:* shared-dictionary code statistics per side: emergent fraction (child-only codes),
survival fraction (parent codes live in child), dead fraction. *Variable/summary:* fractions with
seed-pair (n=2) agreement reported; item-bootstrap CIs. *Intercurrent:* training divergence → one
retry (halved LR) → VOID. *Instrument:* `delta_crosscoder.py` core (REUSED) + a pg port of the
`modal_pg_w4_crosscoder` harvest/train/stats pipeline (NEW-port; no Modal). Gates §5. **Identity
control:** the (PG1, PG1) pair — emergent ≈ 0, survival ≈ 1 — calibrates both fractions' null bands.

**K1 (the MDE).** *Population:* the 24 banked FT ΔW (CARRY) × 3 faculties (vqa, ocr, caption).
**Amendment A2 — the roster is pinned to `plenum_agg_fc`, verified from the artifact:** its `law`
block reads `n_units_fit = 24`, `faculties = [vqa, ocr, caption]`, `n_rows = 72`, with `excluded`
naming `pi0` and `pi05` explicitly ("no measured grid row / no census / no sim"). This is the same
fit the parent's retraction table reports as grounding-excluded — all four of its numbers reproduce
from this artifact (membership ΔLOO −0.004340 p 0.5347 · ‖ΔW‖ −0.859324 p 0.9505 · similarity
−0.091806 · r2_aug −0.995717) — and the parent labels it "n=26" where the artifact says 24, a
doc-side unit-count slip that changes no number, since K1 re-runs the fit rather than quoting it.
Binding here rather than to `plenum_agg_final2` (whose `law` is `n_units_fit = 26`, 4 faculties,
104 rows) is **load-bearing for K2**: the 26-unit population is 24 FTs **+ π0 + π0.5**, so fitting
there would put K2's two sealed "out-of-family" predictions inside the fit population.
*Contrast:* footprint(u,f) added as a fourth predictor to the **frozen PLENUM fit pipeline, reused
verbatim** (same LOO-by-unit, same permutation + CI rules, same 72-row outcome table from
`plenum_agg_fc`). *Variable:* ΔLOO(footprint | the three dead predictors), unit-bootstrap CI,
permutation p; the frozen conjunction is CI-based (CI-over-p, as PLENUM). *Intercurrent:* GGN
non-convergence for a faculty → those cells VOID, m adjusted, disclosed. *Summary:* ΔLOO + CI +
sign. *Instrument:* `specter_core` GGN (streaming-Fisher mode, **fp32 certify**) for faculty
curvature subspaces at PG1 (top-r, r frozen after the dry-run, before any real footprint);
faculty losses = the LACUNA battery tasks under the same shell. **Honest scope:** the outcome
labels are already known to us — this is confirmatory-grade only through the frozen pipeline +
mechanical predictor computation (the footprint code never reads labels); the clean out-of-sample
test is K2 and every future unit. Stated in the result doc verbatim.

**K2.** Footprints for the π0/π0.5 writes; **sealed predictions** of their known survival patterns
(π0 all-dead, π0.5 faculty-split) emitted mechanically from the K1-fitted direction before K2
numbers exist.

**K3.** n\* via the QUORUM swap-shell over removal rank, ported to the mm capability readout
(forced-choice VQA under the LACUNA shell): n\*(PG1-VQA), n\*(π0.5-VQA). π0: impossible cell
(nothing retained to remove). *Summary:* n\* with the QUORUM ladder rules + planted-rank-1 positive
control; one sealed footprint→n\* prediction each.

**K4.** Stiff-band / Q⊥energy census of the π0, π0.5 writes (`carry_core`, `ration_core` on banks)
— exploratory census, labeled.

## 3. Design — MDE and ordering

**MDE = K1.** Banked weights, banked labels, one new measurement family (faculty-curvature
subspaces). Decisive both ways: a fourth dead family upgrades PLENUM's null to "not even the
QUORUM-validated predictor"; a live one is the program's first pre-training triage signal.
Order: §0 checklist → S (cheap, all-units) → K1 → K2 → X ∥ K3 → K4. Arm X is the expensive tail
and the only training arm; it starts only after its P1 port preflight and identity-pair control are
green.

## 4. Data & units

Frozen manifests: LACUNA item manifests (REUSED; discovery halves only for harvests), CARRY ΔW bank
(sha-asserted), `plenum_agg_fc` label table (sha-asserted, read-only), checkpoints per the PLENUM
bindings. New: crosscoder activation shards (content-hashed at harvest; layer/site/pair/seed in the
shard name). No new external datasets.

## 5. Controls (each with FAILURE signature)

| control | gates | FAILURE looks like |
|---|---|---|
| P1 crosscoder port: reproduces `_code_stats`/`_fvu` on a synthetic planted-feature pair (known emergent frac) | Arm X | port drift → halt-fix |
| P2 identity pair (PG1, PG1): emergent ≈ 0, survival ≈ 1 | X null bands | identity pair shows "emergent" features → instrument VOID |
| P3 planted rank-1 capability reads n\* ≈ 1–2 | K3 | large n\* on planted → readout VOID (QUORUM rule) |
| P4 SPECTER fp32 certify vs FD on probe directions | K1/K2 | bf16-floor artifacts → recompute fp32 |
| P5 ppl anchor digit-exact per load; shell identity vs LACUNA banked reads | all forwards | drift → row VOID |
| N1 base-matrix control on every srank/band statistic | S, K4 | base matrices fail the band too → statistic census-only, no verdict |
| N2 Haar / matched-rotation nulls for every overlap | S | null band ≈ signal → no structure claim |
| N3 label permutation through the frozen fit pipeline | K1 | permuted labels score like real → pipeline leak, halt |
| N4 behavioral patch gate per crosscoder side (reconstruction into the forward preserves that side's battery score within tolerance) | X | gate fails → that pair VOID (the PLENUM feature lesson: FVU health ≠ identity) |
| seeds | X (2/pair), K subspace draws | sign flips → unstable, no verdict |

## 6. Frozen decision rules

- **K1:** the §1.3 CI rule, both directions registered; CI-over-p on any disagreement (house rule).
- **X:** fractions labeled against the identity-pair null bands only; π0-pair verdicts additionally
  scope-capped if N4 fails on the π0 side (pre-committed language: "features unmeasurable through
  this forward", not "erased").
- **S:** H_core-survives iff the 26-unit consensus beats the matched-rotation null band (same z
  convention as invariant_core); overlap claims only past N2.
- **K3:** QUORUM's frozen ladder rules verbatim; report n\* WITH magnitude.
- No post-unblind rule swap; wrong rules get both readings, labeled.

## 7. SAP

BH q=0.05, three families, m disclosed: **F-K** {K1 ΔLOO, K2 two sealed-prediction scores, K3 two
footprint→n\* predictions} m=5 · **F-X** {install emergent, π0 survival, π0.5 survival} m=3 (per
site pooled only on sign agreement) · **F-S** {core-survives, hop-disjoint} m=2. Everything else
census. Bootstrap CIs everywhere; seeds/sites reported unpooled.

## 8. Threats

| threat | bound |
|---|---|
| π0's mm forward is degenerate → harvest garbage | N4 per side + pre-committed scope language |
| curvature subspace rank choice tunes the K1 result | r frozen at dry-run on synthetic + control faculties before any real footprint |
| K1 outcome labels already known | frozen pipeline + mechanical predictor + N3 permutation + K2/K3 sealed out-of-family predictions; disclosed in the claim |
| crosscoder capacity confound (dict size ↔ emergent frac) | dict size frozen from the PG2 port default; capacity sweep census-only |
| spectral bands unfailable | N1 mandatory (two prior instances caught) |
| Modal-era code assumptions in the port | P1 synthetic + the port runs the same `_code_stats` math |
| quota/wall-clock | X is the cut-density arm (seeds 2→1 floor, sites 2→1 floor); units/pairs never cut without a recorded rule |

## 9. Runbook (autonomous)

1. §0 freeze-blocking checklist (U3 residual closed + P1 green) → freeze (ledger, manifests, seals).
2. Offline gate: weight-free dry-runs (fit-pipeline with planted predictor; consensus on toy Grams;
   crosscoder stats on synthetic; n\* ladder logic) — replaying one known event each.
3. Arm S (census + 2 tests) → journal predictions → unblind.
4. K1 (footprints computed blind → N3 → the one CI test) → K2 sealed predictions → score.
5. Arm X: P1/P2 → pairs (identity pair first) → gates → fractions.
6. K3 (P3 first), K4.
7. Aggregate → MAP.md cells appended (verdict + pointer, never numbers) → figures → **critic pass
   (different model, mandatory)** → fold/rebut → registries.
   Pivots: any gate VOIDs its cells terminally; a dry pool falls back per house instance ladder;
   nothing waits idle.

## 10. Artifacts & figures

`results/tessera_*/out/{metrics,controls}.json` + shards; registry per figure/number. Figures:
F1 the spectral atlas (all units × components: spectra + srank vs base-control band — complete
sweep); F2 the 26-unit consensus (core overlap ± nulls, VLA units highlighted); F3 K1 scatter
(footprint vs survival, per faculty, fit ± CI, permutation band); F4 crosscoder fractions per pair
(identity-pair band shaded); F5 n\* ladders with planted control.

## 11. Prediction grid (filled at unblind)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | K1 ΔLOO(footprint) + CI + sign | destroys / protects / nothing-still | | |
| 2 | K2 sealed scores (π0, π0.5) | hit / miss | | |
| 3 | install emergent-feature fraction | ≈0 (PG2 verdict replicates) / >null | | |
| 4 | π0 feature survival | present-unread / erased / VOID | | |
| 5 | π0.5 feature survival | rides PG1 features / new-features surprise / VOID | | |
| 6 | 26-unit core consensus | survives / VLA breaks it | | |
| 7 | cross-hop subspace overlap | Haar-disjoint / shared channel | | |
| 8 | n\*(PG1-VQA), n\*(π0.5-VQA) + footprint predictions | compact / redundant; hit / miss | | |
| 9 | gates + VOIDs fired | enumerated | | |

## 12. Budget

GPU-h + run counts only. S ≈ 15 (CPU-heavy + 1 GPU job) · K1 ≈ 55 (GGN subspaces + footprints) ·
K2 ≈ 8 · X ≈ 150 (harvest + 6 pair-seeds × 2 sites + identity pair; p5 H100) · K3 ≈ 70 (two rank
ladders + controls) · K4 ≈ 5. **Cap 320 GPU-h**; X is the density-cut arm (seeds/sites floors §8);
the §0 checklist and Arm S are the free-shot class.

## 13. Reuse ledger (verified against `main` @ `47a299b` on 2026-07-31; re-verify at freeze)

| surface | status | evidence |
|---|---|---|
| `infra/pg/delta_crosscoder.py` | REUSED | ls verified on main |
| `infra/modal_pg_w4_crosscoder.py` `{_harvest_paired_layer,_train_crosscoder,_code_stats,_fvu}` | PORT SOURCE | grep verified (`:317,370,453,486`) |
| `infra/pg/specter_core.py` (GGN, fp32 certify) | REUSED | ls verified |
| `infra/pg/quorum_core.py` (n\* ladder + planted control) | REUSED | ls verified |
| `infra/pg/{carry_core,ration_core,cleave_core}.py` | REUSED | ls verified |
| invariant_core `_consensus_gram*` + analytic matched-rotation null | REUSED | grep verified (3 jobs) |
| `infra/pg/{lacuna_core,lacuna_shell}.py` + battery/forced-choice | REUSED | on main (PLENUM merge) |
| PLENUM frozen fit pipeline (LOO/permutation/CI) | REUSED | bind exact module at freeze |
| `plenum_agg_fc` labels · CARRY ΔW bank · SPECTER banks | REUSED (S3, sha-assert in-run) | result docs |
| pg crosscoder harvest/train job | **NEW (port)** | verified absent from `infra/aws_pg/jobs/` |
| footprint(u,f) computation | **NEW** (composes specter_core + banks) | verified absent |
| n\* mm-readout port | **NEW** (thin: quorum_core + lacuna_shell) | verified absent |
| consensus-roster extension (26 units) | **NEW** (thin: roster arg) | verified absent |

## 15. Pre-freeze amendments (2026-07-31, before any TESSERA measurement)

The spec was authored NOT-YET-FROZEN. These are edits to the contract made before the freeze, each
with the evidence that forced it. Amendments A6–A9 exist because the autonomous-execution rule says
an unspecified threshold is a **spec defect to fix before freeze**, not a fork the executor may
resolve at runtime — each of these would otherwise have made the run stop and choose.

| id | what changed | why |
|---|---|---|
| **A1** | §0 checklist item 1 is one CPU job (`tessera_u3.py`, 0 GPU-h), not a zero-compute census read | the banked expert census is ABSOLUTE (`plenum_census.py:332`) and its `n_nonzero` is literally `len(rows)` (`:102`) — the matrix COUNT, not a movement count. And no film-checkpoint census exists. So "the expert moves while the LM sits at zero" had never been measured. |
| **A2** | K1's roster pinned to `plenum_agg_fc` = 24 units × {vqa, ocr, caption} = 72 rows | verified from the artifact's `law` block, which also lists `pi0`/`pi05` in `excluded`. Binding to `plenum_agg_final2` (n=26 = 24 FTs **+ π0 + π0.5**) would put K2's two sealed out-of-family predictions inside the fit population. |
| **A3** | PLENUM's format/capability dissociation is NOT carried forward | §4.1e is retracted in the parent; TESSERA inherits the surviving statement instead. |
| **A4** | Arm S's srank column is **expected census-only on arrival**, pre-committed | PLENUM's N1 base-matrix control already withdrew the srank band on every unit it measured ("the BASE matrices fail it too"). S's verdict-bearing content is the principal-angle and consensus tests; a band withdrawn by its own control must not be read as a TESSERA finding. |
| **A5** | retries come out of Arm X's density-cut ladder first | §12's arms sum to 303 GPU-h against the 320 cap, and §5/§8 provision an X halved-LR retry and a P4 fp32 recompute that the 17 GPU-h of headroom does not cover. |
| **A6** | **Arm S's subspace rank is r = 64** (principal angles between raw-ΔW subspaces) | `specter_core.LANCZOS_TOPK = 64` is already frozen in this program; inheriting it beats minting a new tuned constant. |
| **A6b** | **K1/K2's footprint rank is r = 679**, with {20, 50, 350, 679} reported as a labelled census and never searched | supersedes A6 for the footprint, which is a DIFFERENT object from A6's: a curvature basis, not a raw-ΔW subspace. 679 is the rank at which QUORUM validated the predictor (its Arm-3 `curvature_footprint` is `census[679]["susceptibility"]`), so K1 tests the predictor QUORUM validated rather than a new quantity sharing its name. It is also the safe end of a known instability: CLEAVE R1 found the low-rank Q subspace reproduces at only 18.6% agreement at r = 20, so a footprint read at small r would inherit that. The §7 F-K family contains the r = 679 test only. |
| **A7** | **N4's "within tolerance" is a CI rule, not a magic number**: the patched forward must land inside the item-bootstrap 95% CI of that side's unpatched battery score; outside ⇒ that pair VOID | the house CI-over-p rule, and it keeps the gate failable in both directions. |
| **A8** | **P1 passes iff** the recovered emergent fraction brackets the planted fraction within 2× in both directions **and** FVU < 0.5 | a degenerate crosscoder reads FVU ≈ 1, so the FVU leg is what makes "emergent ≈ 0" meaningful rather than vacuous; the 2× bracket is two-sided, so a port that over-reports emergent fails just as a port that under-reports does. |
| **A10** | **K3's removal object is named**: n\*(PG1-VQA) removes rank from the **install write** (PG1 − gemma-2b); n\*(π0.5-VQA) removes rank from that **same install write** while scoring π0.5's retained VQA | §2 K3 says "n\* via the QUORUM swap-shell over removal rank" without naming what the rank is removed FROM, and the two obvious readings are not equivalent. QUORUM's n\* is always "rank removed from the write that CREATED the capability". VQA was created by the install hop, not by the π0.5 hop — removing the π0.5 write would move π0.5 back toward PG1 and *raise* VQA, which is why the naive reading is not merely different but backwards. Removing install-write directions and scoring both units on the same ladder asks the sharper question anyway: **does π0.5's retained VQA ride the same directions PG1's VQA needs?** Same-n\* ⇒ retained-by-riding; different-n\* ⇒ π0.5 re-encoded it. π0 stays an impossible cell (§2 K3) — nothing retained to break. |
| **A14** | **Arm X trains at `steps = 20000`, `lr = 1e-3`, superseding A9's port-inherited `CC_TRAIN_STEPS = 4000` / `CC_LR = 1e-4`** | REQUIRED and made visible because A9 froze those values and this changes them after seeing a preflight. P1 at the A9 defaults could not recover a PLANTED 0.1111 emergent fraction (recovered 0.0002) at any dictionary width, with or without noise. The pre-registered budget sweep found the cause: at lr 1e-4 all 32768 latents read "live" — a degenerate dictionary that reconstructs by smearing across every latent, which puts every decoder norm at r ≈ 0.5 and leaves the classifier nothing to classify. At lr 1e-3 / 20k steps the dictionary converges to 943 live latents against 576 true atoms and recovers 0.0679, clearing the frozen bar of planted/2 = 0.0556. Arm X may run only at the setting that passes P1, and every Arm X number carries this setting. |
| **A13** | **P4 uses SPECTER's own vqa-leg FD config: `h_rel = 0.25`, `tol = 0.1`, NOT GATED; a bank is gated instead on its materialization fidelity (< 1e-8) and Lanczos convergence** | `specter_gate0.py:188` freezes `fd_cfg = {"ppl": (1.0, FD_REL_TOL, True), "vqa": (0.25, 0.1, False)}`. Every K1 faculty operator is built by `build_vqa_item`, so it is a vqa-loss item and that is the leg that applies. Two preflights applied the *ppl* leg's step (1e-3, then 5e-2) and gated on `FD_REL_TOL`; both pinned rel at exactly 1.0000 — `q_fd = 0`, the perturbed forward returning bit-identical logits because the step sat under the bf16 rounding floor. That is the floor SPECTER measures and declines to gate on, its stated reason being that the wiring cannot be loss-selective (the check is label-free and both losses share every line of the differentiation path), so the ppl leg gates the wiring and the vqa leg is reported. This is a correction to which leg was read, not a relaxed threshold: the gate moves to properties this operator can actually certify. |
| **A12** | **H_hop-disjoint gets a SECOND reference null: the FT–FT overlap distribution** (pairs of unrelated fine-tune writes, same matrices, same rank) | the Arm S smoke read every cross-hop overlap at 0.13–0.17 against a Haar band topping out at 0.0325 — 4–5× above null on every matrix, including the three hop–hop pairs that involve no FT roster. Before that can be called a shared channel it has to survive the obvious alternative: **all** large writes may concentrate in the activation-dominant directions these models share, in which case any two writes overlap far above Haar for a reason that has nothing to do with the lineage. Haar is uniform on the sphere and cannot see that. Two unrelated FTs share the energy structure but not the task, so their overlap distribution is the achievable null for "writes overlap because writes overlap". SHARED-CHANNEL is claimed only if the cross-hop overlap also exceeds the FT–FT reference; between the two nulls it is reported as ENERGY-ALIGNED, which is a census statement and not a lineage claim. |
| **A11** | **K3 reads QUORUM's own `score`/`gain_of`, not the LACUNA forced-choice readout** | §2 K3 names the forced-choice readout, but every threshold K3's ladder applies — ρ_break, `MIN_GAIN_FULL`, the planted-rank-1 acceptance band — was calibrated on QUORUM's readout. Keeping frozen thresholds while swapping the readout underneath them imports one instrument's calibration into another, which is the firewall violation the house rule names explicitly. Recorded in the result rather than silently taken. |
| **A9** | **Arm X harvest scale frozen**: dict_size = 16 × 2048 = 32768 (`DICT_EXPANSION` port default), `BATCHTOPK_K` = 100, `CC_TRAIN_STEPS` = 4000, `CC_BATCH` = 2048, seeds (0, 1), sites L9/L14, ≥200k paired tokens per pair | every value inherited from the port source `modal_pg_w4_crosscoder.py:112–124`; the token floor is what makes a 4000-step × 2048-token schedule non-degenerate. Below the floor ⇒ that pair VOID rather than trained on thin data. |

## 14. Self-audit vs the 13 principles

1 falsification tables with opposite-sign registrations (K1 both directions) · 2 sealed
predictions (K2, K3) + frozen pipeline reuse + CI-over-p · 3 identity-pair and base-matrix and
Haar nulls, each failable, each with a FAILURE row · 4 five attributes + instrument identity per
arm; the K1 label-known limitation stated inside the estimand · 5 harvests restricted to discovery
halves; confirmation battery data untouched by any instrument · 6 MAP cells = verdict + pointer;
labels/banks sha-asserted · 7 censuses labeled; feature/storage claims ride gated instruments with
positive controls · 8 §8 with bounds · 9 mandatory different-model critic before DONE · 10 VOID
and scope-capped language pre-committed (π0 pair) · 11 the MDE uses banked data + one new
measurement family; the expensive arm is last and density-cut first · 12 P1–P5 preflights
reproduce known behaviors before any real contrast · 13 ledger line-verified; port source named;
weight-free dry-runs replay known events.
