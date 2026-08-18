# COPERNICUS — result document (W-0 complete, program open)

Spec: `2026-08-17_copernicus_program_spec.md` v0.7, frozen at tag `copernicus-freeze-v0.7`.
Journal: `2026-08-17_copernicus_journal.md`. Ledger: `copernicus_arms.tsv`. Board:
`copernicus_board.md`. Machine report: `copernicus_completion_report.json`.

Every number here is READ FROM the arm's own artifact; none is retyped from prose. Each was
re-derived by a second process (`scripts/copernicus_rederive.py`, §9.7) — **zero disagreements
across all five banked arms**.

---

## 1. What is decided, and what is not

| arm | item | verdict | artifact |
|---|---|---|---|
| **CO-A2** | 86 | **MECHANISM-CLEAN** (scoped to the lr ladder) | `results/copernicus_a2_score4` |
| **CO-B3** | 24 | **REFUTER-FIRED** (release is depth-uniform) | `results/copernicus_a2_score4` |
| **CO-M4** | 54 | **REFUTER-FIRED** (core no more diffusive than matched-random) | `results/copernicus_m4c` |
| **CO-F1** | 74 | **REFUTER-FIRED** (γ² is not the sink address) | `results/copernicus_f1` |
| **CO-A1** | 27 + 87 | **VOID-INSTRUMENT** — item 27 is NOT decided | `results/copernicus_a1` |

The payload question (item 27) remains open. A voided arm decides nothing, and the measurement it
produced — which is intact, and reported in full below — is not a verdict.

## 2. CO-A2 (item 86) — the last named confound on the bedrock, closed on one axis

Unrotated S_net −3.6863, hadamard −0.0413; core delivery 0.170 → 2.319. The lr ladder (18 points,
6 admissible arms, brackets hadamard's ppl 20.639) predicts **[−4.0716, −3.3438]** at that ppl and
hadamard sits **above** it; on path delivery **[−4.0721, −3.2890]** against −0.1177, also above, so
net and path agree and SPLIT does not fire. Precision floor passes 10× over (half-width 0.3639
against a release gap of 3.6449). Exact 3-vs-3 permutation against the nearest-ppl admissible arm
(`lr:8e-5`): complete separation, p = 0.05, the attainable floor.

Fitted ladder slope **−0.0433**: across the degradation range, more damage goes with slightly LESS
release — the opposite sign to the deflationary account.

**Scope.** One ladder survives. The init-noise ladder never bracketed (19.475–19.565 against
20.639) and §2.2 forbids extending it; the single frozen bisection belongs to lr and was spent on
`lr:8e-5`. So the claim is *learning-rate degradation does not explain the release*, not *no
degradation does*. The noise mechanism is COVERAGE-IMPOSSIBLE and stays named.

## 3. CO-B3 (item 24) — the depth prediction does not survive

Interior layers whose release exceeds L17's: **8, 8, 8 of 16** across seeds, against a frozen ≥12
in ALL seeds. §11 logged "release strong interior, weak L17" (mid), written before the per-layer
field existed anywhere — the mq2 atlas carries `layer=null` on all 397 rows, which is why the rider
was chartered. The release is not interior-concentrated in the pre-registered sense.

## 4. CO-M4 (item 54) and CO-F1 (item 74)

**M4.** All six SGD cells' paired D(core) − D(random) intervals cover zero. Motion is strongly
diffusive in absolute terms (D ≈ 0.23–0.39) but a matched-random subspace of the same width is
equally so. Ran on banked TENANT lag banks at zero GPU.

**F1.** γ² as a sink-address predictor: mean Jaccard **0.0273 [0.0197, 0.0352]** against the
activation-magnitude scorer's **0.4764 [0.4371, 0.5161]** over its own banked cells — ~17× worse,
no overlap — while still above M-8's random scorer. Spearman(γ², sink leverage) negative or null at
all five normed sites; the sink address carries LESS gain than its surroundings everywhere
(0.54–0.88). Zero bottom-decile-γ flags, so §8's manufacture-spikes threat did not materialise.

## 5. CO-A1 (items 27 + 87) — VOID-INSTRUMENT, and the measurement underneath

**Why it voided.** Two independent frozen conditions, both recorded in the journal BEFORE the
confirmation half was computed:

1. §6.1.6's permutation-twin gate FAILED: `twin_topenergy` 0.19843 above its one-hot reference band
   (hi 0.14436). `twin_core` passed (0.10092 inside hi 0.11682).
2. `decisive_k` is None: `anti` is saturation-flagged at every width including k=2, so no k leaves
   all three adjudicated banks below the flag.

Four instrument gates PASSED, including an **exact** anchor reproduction — clean ppl
22.42582860877315 against the anchor's 22.42582860877315 (Δ = 0.0000), core-k128 damage Δ = 0.3154
against a tolerance of 9.8222.

**The measurement, shipped per §6.1.4 / §6.1.5 / §5.** C half, clean ppl 21.1182:

| k | core | anti | topenergy |
|---|---|---|---|
| 2 | +0.8764 | +4.3165 SAT | +1.6991 |
| 8 | +1.0807 | +4.9457 SAT | +5.7561 SAT |
| 32 | +1.2275 | +6.2171 SAT | +13.1984 SAT |
| 128 | +1.2178 | +4.7963 SAT | +20.5357 SAT |

core is the only adjudicated bank that never saturates; both rivals damage more at every width.

* **equal-ENERGY** (k_b = **2** — the top two activation-energy coordinates already carry core-128's
  D-half energy): core − kb_topenergy = **−0.4813 [−0.5101, −0.4540]**.
* **set difference** (dim 128): core⊖topenergy **+0.0361**, below its matched-dimension random draw
  (+0.0669); topenergy⊖core **+12.8830**; contrast −12.8469 [−13.2399, −12.4366].
* **§6.1.7 small-k gate FIRES**: core⊖topenergy at k=8, contrast +0.3180, one-sided lower bound
  +0.3104 against m_sup 0.1059.
* Context: SCOPE (full residual) core 12.8508 vs topenergy 42.9030; layer groups 0.5274 (6 highest
  ACT-ratio) vs 0.2916 (6 lowest); mean cos²(core, topenergy) = 0.2300, under c* = 0.25.

Both halves of §11's CO-A1 prediction are borne out by these numbers. **The verdict of record is
still VOID-INSTRUMENT**, and the two statements are kept apart deliberately: the payload register
does not move on a voided arm.

## 6. Two instrument-design findings for the successor (spec changes, not executor calls)

1. **A ppl-scale saturation cap cannot survive an adjudicated set containing `anti` and
   `topenergy`.** Round 1 moved topsigma OUT of the adjudicated set so a saturating control could
   not decide the arm; the set it left contains two banks that saturate 10×-clean by construction.
   §2.1 says in the same breath that "saturation is GRACEFUL on the ΔNLL scale" and "cap_sat is a
   reporting flag, not an exclusion" — both true, and the ΔNLL column above shows it. A cap defined
   on ΔNLL would not have this failure mode.
2. **A single twin against a 5-draw band has a real false-failure rate on a heavy-tailed
   statistic.** The twin and its references are genuinely exchangeable (verified by reading
   `coordinate_permutation_twin`: it reindexes a one-hot bank's rows, giving a uniform random
   128-subset, exactly what `twinref_onehot` draws). Damage from removing 128 random coordinates is
   heavy-tailed here, because a draw catching a massive-activation coordinate jumps. The house rule
   that a gate which cannot fail is a defect has a mirror: a gate that fails on a draw.

Neither was changed after the fact. Both are named so the arm can be re-specified and re-run.

## 7. Provenance

Freeze tag `copernicus-freeze-v0.7`. Frozen 24-delta manifest sha256 `ca2aa04b0c47531d…`. Grid
banks `results/copernicus_a1_banks` (522 banks, all hashes distinct and verified on load).
Topenergy banks + γ twins published at `results/copernicus_a1/out/topenergy_banks.npz` with
`topenergy_manifest.json` (126 + 126 hashes, D-half provenance, do-not-regenerate contract) for
SHACKLETON V1(a) to consume. A2 thresholds sha256 `e651582246a783a9…`, frozen after the unrotated
reference and before any ladder delivery was read.

Figures: `figures/copernicus_a1_dose_{D,C}.{png,pdf}`, `figures/copernicus_a2_ladder.{png,pdf}`.

---

# v0.8 AMENDMENT RESULTS (session 2)

Contract: `2026-08-17_copernicus_amendment_v08.md`. No v0.7 banked verdict moved. All six banked
arms re-derive by a second process with **zero disagreements**.

| arm | item | verdict | artifact |
|---|---|---|---|
| **CO-A1r** | 27 + 87 | **AMBIGUOUS** — item 27 still UNDECIDED | `results/copernicus_a1r2` |
| **CO-A2n** | 86 | **COVERAGE-IMPOSSIBLE** — for a measured reason | `results/copernicus_a2n_score` |
| DOC75 | 75 | CLOSED (no avoidance-ratio row ships) | audited, journaled |

## CO-A1r — the repairs work; the verdict does not resolve

Run 1 VOIDED and the new twin battery is why: the topenergy twin population separated from its
reference (p = 0.032). Diagnosed empirically before any fix — the constructions ARE exchangeable
per layer (support uniform over 4000 draws, 250.0 ± 14.8 vs 250.0 ± 15.8), but my twin seeds
`11/23·(r+1)+L` COLLIDED across draws (28 of 90 cells; the references' 900 spacing had none), so the
five "independent" draws were correlated. **The amendment's own new gate caught a defect in the
executor's code on its first outing.** Fixed to 10000/20000 spacing, re-run as the second of §A1.3's
two permitted jobs, both runs reported.

Run 2: every instrument gate PASSES, twin batteries pass (core p = 0.548, topenergy p = 0.690),
MEASUREMENT-VALID k = [2, 4] → **decisive k = 4**. §A1.1's replacement works — the arm scores
instead of voiding.

**§A1.1's "decisive k ≡ 128 unconditionally" could not bind**, and this was computed and journaled
BEFORE the run: on the v0.7 C half `topenergy/128` breaches both clauses (ΔNLL 20.54 > ln 1000;
half-width 1.042 > 0.10) and `anti/128` breaches precision (0.1112). The largest all-valid width was
4, and C2's 165 windows widen intervals further.

Decisive cells at k = 4 on C2 (clean ppl 21.0079):

| cell | point | 95% CI |
|---|---|---|
| core vs random | +0.9882 | [+0.9657, +1.0104] |
| equal-ENERGY: core − k_b topenergy (k_b = 2) | **−0.7299** | [−0.7616, −0.6988] |
| core⊖topenergy vs matched-dim random | **−0.0451** | [−0.0489, −0.0413] |
| core⊖topenergy − topenergy⊖core | −14.1553 | [−14.5477, −13.7785] |

**Why nothing fired.** `a1r_equal_k_adjudicating` FAILED — mean cos²(core, topenergy) = 0.4790 over
c* = 0.25 — so the fallback governs. TRAFFIC's fallback form requires core⊖topenergy INSIDE the
matched-dimension random band; it measured BELOW it. "Below the band" is a third state the branch
set does not name. SINK-SPECIFIC, EXTREMES and ARTIFACT are all excluded by the numbers above.

§A1.3's director row predicted TRAFFIC — it did not fire, for that coverage reason, though the
equal-ENERGY contrast points hard in the traffic direction and replicates the v0.7 sign on unseen
windows. The small-k row DID land: `a1r_small_k_residual_sink_specific` PASSES (+0.3084).

## CO-A2n — the noise axis is obstructed, and now we know by what

The calibration swept σ ∈ {3e-2, 1e-1, 3e-1, 1} and DOES reach the target (σ=1.7e-1 → ppl 20.814,
3e-1 → 24.621, against hadamard's 20.639), so §A2's anticipated "noise saturates below target"
branch is not what happened. The scored ladder failed to bracket because **the arms that bracket are
excluded by the denominator-intactness gate**: the v̂ column Spearman degrades monotonically with
noise magnitude — 0.85 (3e-2) → 0.82 (1e-1) → 0.81 (1.7e-1) → 0.77 (3e-1) — crossing the reference
band's lower edge (0.7664) exactly as the noise grows large enough to match hadamard's cost.

For this mechanism, "denominator-intact" and "damaging enough to bracket" are in tension. That is a
measured property of the noise axis, not a shortfall of the sweep. `noise:1.7e-1` misses by **0.0013
on one seed** — recorded, and explicitly not acted on.

Context that cannot be scored: every noise arm's release signature sits between −3.51 and −3.77
across ppl 19.56 → 24.62 while hadamard sits at −0.0413. Two of those arms are inadmissible, so this
is a context row, not a verdict.

**Item 86:** CO-A2's banked scope stands unchanged. The noise axis stays open with a measured
obstruction rather than an unreached target.

## W-F tier (session 2)

| arm | item | verdict | artifact |
|---|---|---|---|
| **CO-B2** | 23 | **REFUTER-DID-NOT-FIRE** — the shadow account survives | `results/copernicus_b2b4` |
| **CO-B4** | 25 | **REFUTER-DID-NOT-FIRE** — but barely; L0 weaker as predicted | `results/copernicus_b2b4` |
| **CO-B6** | 61 | **REFUTER-FIRED** — the shadow is learned, not newborn | `results/copernicus_b6` |
| DOC75 | 75 | CLOSED | audited |
| CO-B1 | 22 + 75 | in flight (LOO 9/24) | `results/copernicus_b1` |

**CO-B2 / CO-B4.** The L17 output shadow aligns with the effective output map's least-sensitive
directions at cos² **0.22652**, against a Haar band of [0.01464, 0.01660] and a spectrum-preserving
rotation-twin band of [0.01438, 0.01644] — ~14× both nulls, which agree with each other closely
enough to rule out either accidentally measuring the map's conditioning. §3's named killer ("cos²
at Haar") does not fire. The L0 embedding analogue clears its nulls only 1.26× (0.02136 vs a Haar
upper edge of 0.01691), so §11's "L0 shadow weaker than L17's" lands. Context worth keeping: the
UNFOLDED lm_head aligns MORE strongly (0.333) than the γ-folded effective map (0.227) — the shadow
is not made by the output gains. The open BIND-AT-FREEZE loader row is resolved: `_lm_decoder_sd`
drops `lm_head`, so it could not be reused.

**CO-B6.** On OLMo-2-1B across 267 revisions, cos²(step-0 shadow, final shadow) = **0.01535**,
inside the Haar band [0.01507, 0.01660], against a final-vs-final self-band of [0.90466, 0.93002].
The instrument had ~60× the resolution needed to detect persistence. §11's low-mid prediction is
refuted. Scope: B6 is OLMo and B2 is PG1 — this establishes that an output shadow is not
initialisation geometry in general, not that PG1's L17 shadow is learned.

## Parked with precise unlocks (§6.4)

| arm | item | why | unlock |
|---|---|---|---|
| CO-X4 | 13 | no short-run ΔW banked anywhere | a run that banks ΔW or per-layer Grams |
| CO-F3 | 15 | `e_U_series` carries no per-token class/position labels; only per-class means | bank the labels beside the series |
| CO-B5 | 77 | PRAGNANZ banked only K16; no rank-32 endpoint object exists | re-run the ladder at K32, or re-charter against K16 (director's call) |
| CO-V6b | 20 | no J-lens vectors exist | the vectors |
| CO-M4r | 63 | rides M4's fallback run, which was not needed | any step-logged optimizer-swap run |

**A banking-policy finding, not five accidents.** CO-B3 (per-layer terms summed before banking),
CO-X4 (ΔW never banked), CO-F3 (per-token labels dropped after use) and CO-B5 (a voided arm's
endpoint object never written) are one pattern: aggregates were banked and the per-unit objects a
later question needs were not. Four of this program's arms were re-chartered or parked by it.
