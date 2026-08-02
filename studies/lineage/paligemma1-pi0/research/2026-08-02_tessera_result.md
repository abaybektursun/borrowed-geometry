# TESSERA — result

> **Status: EXECUTING.** Arm S is complete and its two rows are reported below. Arm X, K1, K2, K3
> and K4 are in flight or queued; every row they own is marked **PENDING** and none is inferred from
> silence. The §11 grid at the end shows exactly which is which.
>
> Every number here is recomputed from `metrics.json` / weights / `git`, never from a prior summary
> or from this document's own prose.
>
> Spec: `2026-07-31_tessera_program_spec.md` (frozen `tessera-freeze-20260801`, spec sha256
> `1175239ae78afce74f60960781e7ee61062e87e9c0255583de943fc16d2856e7`, UTC 2026-08-01T20:02:46Z).
> Journal: `2026-07-31_tessera_journal.md`. Branch `science/tessera` from `main` @ `47a299b`.

## 1. What was asked

The map (`studies/lineage/MAP.md`, complete at `pending = 0`) is uniform on behaviour and weight
censuses, but its deepest instruments — crosscoder features, diff-SVD geometry, and the July
mechanism arc — had only ever been pointed at the 24 task fine-tunes, never at the lineage
flagships. TESSERA points three probe families at `gemma-2b → PG1`, `PG1 → π0`, `PG1 → π0.5`.

## 2. The freeze-blocking checklist, and what closing it corrected in the parent

### 2.1 §0.1 — the map's `u3` is the PRE-TRAINING CONSTRUCTION

PLENUM §4.3 reads U3's zero LM movement as a statement about the training budget. Two CPU jobs
over banked artifacts show it is a statement about which artifact was censused.

| comparison (VLM half, canonical keys) | comparable tensors | moved | max abs Δ | median rel-Frobenius |
|---|---|---|---|---|
| banked `lacuna_units/U3` vs PG1 | 602 | **0** | **0.0** | **0.0** |
| film@512 vs PG1 | 602 | 602 | 9.5416e-01 | 2.691971e-03 |
| film@4096 vs PG1 | 602 | 602 | 9.5416e-01 | 5.277466e-03 |

*Source: `results/tessera_u3ck2`.* The one shape-differing key is `language_model.embed_tokens.weight`
([257216, 2048] vs [257152, 2048]) — the documented PaliGemma/policy vocabulary padding, recorded
separately from value movement.

And the trained U3 moves at every checkpoint (`results/tessera_u3b`, each step differenced against
that unit's own earliest banked checkpoint):

| U3 step vs 512 | VLM tensors moved | VLM median rel-Frob | expert moved |
|---|---|---|---|
| 1024 | 547/604 | 2.567e-03 | 172/174 |
| 4096 | 547/604 | 4.273e-03 | 172/174 |

**Result 1.** `lacuna_units/U3` is PG1's backbone bit-exactly, so its `rel_frob = 0.000000` is true
by construction. The trained U3 moves its VLM monotonically. PLENUM §4.3's sentence is therefore
neither a budget statement nor a frozen-config statement, and the map's `u3` weight/geometry cells
describe the initialisation rather than the 4096-step endpoint.

*Method note, on the record:* the job's frozen rules did not cover this outcome — they were written
to separate "budget" from "config" and returned BUDGET-STANDS. The construction finding came from a
second job whose four outcomes were frozen before it ran. The v1 rule of that second job counted a
SHAPE difference as movement and returned THIRD-ARTIFACT off one padded key; it was amended
pre-freeze and both readings are on the record.

### 2.2 §0.2 — P1 certifies the crosscoder port

| arm | emergent | n_live | fvu_after |
|---|---|---|---|
| planted (ground truth 0.1111) | **0.0679** | 943 | 0.076 |
| negative control (identical sides) | **0.0000** | 882 | 0.082 |

*Source: `results/tessera_x_p1final`, frozen rule: recovered ∈ [0.0556, 0.2222] ∧ fvu < 0.5 ∧ beats
the negative control.* **PASS.** The control converged to a healthy dictionary and still reported
exactly zero, so the planted arm's 0.0679 is a real recovery rather than a coincidence.

**Result 2 (instrument, and it reaches past TESSERA).** At the port-source default `CC_LR = 1e-4`,
the crosscoder cannot recover a planted 11% emergent fraction at ANY dictionary width (1024–32768),
with or without noise. Its dictionary stays 100% live (32768/32768) and every decoder norm sits at
r ≈ 0.5, while FVU looks healthy (0.05–0.08) throughout. At `lr = 1e-3` / 20k steps it converges to
943 live latents and recovers 0.0679. *Sources: `results/tessera_x_p1budget`, `tessera_x_p1disc`.*

The shared estimator is NOT implicated: fed a decoder with a known after-only block and no training,
`delta_crosscoder.classify_features` recovers 0.111328 against a planted 0.111328 exactly, in both
directions (`tessera_offline`, 20/20). **Open and untested:** whether PG2's W4 "no new features"
verdict — which used this trainer at this same `CC_LR = 1e-4` — shares the degenerate-dictionary
signature. Two banked numbers settle it (`rel_norm_hist`, `n_live`, Modal `pg-results` volume).
TESSERA asserts nothing about W4 until they are read.

## 3. Arm S — COMPLETE

*Source: `results/tessera_s_full2`, exit 0, `smoke=false`, label "CONFIRMATORY — the registered Arm
S test".*

### 3.1 Result 3 — the untouched q/k core SURVIVES the VLA writes

`P_S1_control`: **PASS** — the 24-unit consensus reproduces `invariant_core`'s core on **36/36**
q/k matrices, which is what licenses reading the 26-unit number at all.

**26-unit roster (24 FTs + π0 + π0.5): 36/36 matrices `BEYOND_NULL_below` at k=8, and 108/108 cells
across k ∈ {8, 32, 128}. Zero AT_NULL, zero ABOVE_NULL, all 18 layers.**

The q/k input subspace that all 24 PG1 fine-tunes jointly leave untouched remains jointly untouched
when π0 and π0.5 join. The VLA hops rewrite the model into a robot policy and drive its multimodal
behaviour to the floor, and they still do not write into the directions the task fine-tunes also
avoid.

*Pre-registration:* predicted at 3/36 with 33 matrices uncomputed (journal, 2026-08-01): "≥30/36 at
k=8". Landed 36/36. The named falsifier — a core confined to early attention, with layers 2–9
arriving last under lexical key order — did not fire at any layer.

### 3.2 Result 4 — cross-hop overlap is ENERGY-ALIGNMENT, not a lineage channel

| pair | n | median overlap | 95% CI | SHARED | ENERGY-ALIGNED | ANTI |
|---|---|---|---|---|---|---|
| install~pi0 | 126 | 0.06436 | [0.05630, 0.07380] | 0 | 126 | 0 |
| install~pi05 | 126 | 0.05544 | [0.05157, 0.06117] | 0 | 126 | 0 |
| pi0~pi05 | 126 | 0.04743 | [0.04419, 0.05451] | 0 | 125 | 1 |
| install~ft24 | 108 | 0.14750 | [0.13013, 0.17153] | 6 | 102 | 0 |
| pi0~ft24 | 108 | 0.08401 | [0.07737, 0.10089] | 0 | 108 | 0 |
| pi05~ft24 | 108 | 0.06216 | [0.05793, 0.07231] | 0 | 107 | 1 |

Every median exceeds the Haar p97.5 of 0.0325. **Against the Haar null alone, all 702 cells read
SHARED-CHANNEL** — a lineage-wide shared write channel across the install hop, both VLA hops and the
FT family. Against the unrelated-FT reference (amendment A12), **694 of 702 read ENERGY-ALIGNED**;
6 SHARED-CHANNEL, 2 ANTI-ALIGNED.

**The overlap is what any two large writes on these models produce.** Two unrelated fine-tunes reach
the same overlap the lineage hops reach, so the excess over Haar carries no lineage-specific
information — it is the energy-location of writes that CLEAVE and QUORUM had already documented,
surfacing in a statistic whose null could not see it.

*Method note.* A12 was registered and implemented after a layer-0 smoke and BEFORE any full-scale
overlap number existed. The Haar null is arithmetically correct — its drawn mean matches the
analytic r/n to four decimals (`tessera_offline`) — and it was still the wrong null for this
question. **A verified null is not a sufficient null.**

## 4. Arms X, K1, K2, K3, K4 — PENDING

Nothing is reported for these. Their rows in §6 are marked PENDING with the artifact that will fill
them. Caveats already on the record, recorded BEFORE the numbers they bear on, so they cannot later
read as excuses:

- **K1 power.** The curvature footprint is near-constant across faculties within a unit. At 7 of 24
  units: between-UNIT sd of the mean footprint 0.01530, within-unit between-FACULTY spread mean
  0.00647 (max 0.01600, min 0.0007). Faculty-specific range is ~42% of between-unit range. A null
  ΔLOO must therefore be reported as "this footprint had limited faculty-specific range on this
  population", not as "curvature does not predict survival".
- **K1 operator scope.** `n_spikes = 0` at all 18 vqa layers and 2/18 for ocr and caption, so the
  faculty curvature subspaces are overwhelmingly band-completion-driven. Materialization fidelity
  (≤3.7e-15 against a 1e-8 assertion) certifies that the dense Q matches its closed form; it does
  not certify that the operator found real curvature spikes.
- **Arm X nulls.** The shuffle null is PAIR-dependent (identity 0.187/0.180 at L9, 0.261/0.272 at
  L14; π0 0.0283 at L9), so each pair is read against its OWN shuffle null, not a pooled one.
- **Arm X `survival_fraction`** is defined as `1 − emergent_fraction` and carries no independent
  information. The erasure question is answered by `lost_fraction` (before-only latents).

## 5. Figures

`tessera_figures.py` → PNG + PDF, provenance footer on each. F2 (26-unit consensus vs its
matched-rotation band) and F7 (the COMPLETE cross-hop sweep: every pair × every matrix against BOTH
nulls) render from Arm S. F3, F4, F5 render explicit PENDING placeholders until K1, Arm X and K3
land.

## 6. §11 prediction grid

| # | quantity | observed | verdict |
|---|---|---|---|
| 1 | K1 ΔLOO(footprint) + CI + sign | PENDING | PENDING |
| 2 | K2 sealed scores (π0, π0.5) | PENDING | PENDING |
| 3 | install emergent fraction | PENDING | PENDING |
| 4 | π0 feature survival | PENDING | PENDING |
| 5 | π0.5 feature survival | PENDING | PENDING |
| 6 | 26-unit core consensus | 36/36 at k=8; 108/108 over k∈{8,32,128}; P-S1 PASS 36/36 | **SURVIVES** |
| 7 | cross-hop subspace overlap | 694/702 ENERGY-ALIGNED, 6 SHARED, 2 ANTI; all above Haar | **ENERGY-ALIGNED, not a lineage channel** |
| 8 | n*(PG1-VQA), n*(π0.5-VQA) | PENDING | PENDING |
| 9 | gates + VOIDs fired | offline 20/20 · §0.1 CONSTRUCTION · §0.2 P1 PASS · P-S1 PASS · Arm X P2 0.0000 ×4 | ENUMERATED |

## 7. Amendments

A1–A14, all pre-freeze except where noted, each bound to the artifact or source line that forced it.
See spec §15. The two that changed a verdict: **A12** (the unrelated-FT reference null, which flipped
694 of 702 cells in row 7) and **A14** (the crosscoder training setting, without which Arm X would
have run on an instrument that cannot recover a planted signal).
