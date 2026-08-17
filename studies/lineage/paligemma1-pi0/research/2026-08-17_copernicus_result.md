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
