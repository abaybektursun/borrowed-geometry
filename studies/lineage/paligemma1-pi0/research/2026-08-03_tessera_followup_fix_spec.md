# TESSERA-FOLLOWUP-FIX — pre-registration: fold the critic pass, run the missing controls, certify the map comprehensive

> **What this is.** The mandatory fold of TESSERA's different-model critic pass (17 findings: 12
> CONFIRMED-DEFECT, 5 PLAUSIBLE), plus the controls that pass demanded, plus a comprehensiveness
> certification of the map itself. Three arms: **F** (fold every finding into the record, each with
> a mechanical acceptance check), **C** (the new control measurements — the seventh crosscoder pair,
> the N4 patch-back, the re-based D1 denominator, the free `W_dec` read, the A12 lower-branch
> recount, and the PG2 feature re-measurement that Result 10 left as a hole), **G** (map/registry
> consistency gate + a priced census of every remaining open cell). Done = every finding folded or
> rebutted in writing, every new control adjudicated under rules frozen before its data, MAP and
> registries consistent, and a re-audit pass (different model) confirming the fold landed.

## 0. Status & provenance

- **Type:** remediation + controls pre-registration. **NOT YET FROZEN.** Post-critic corrections to
  the TESSERA result are labeled corrections (no silent edits, no post-unblind rule swaps: where a
  frozen TESSERA rule was wrong, both readings stay in the doc, labeled).
- **Freeze mechanics:** work on `science/tessera` (continue the worktree
  `../ntm-frozen-gemma-tessera`); tag `tessera-fix-freeze-2026-08-03` + spec sha256 + UTC before any
  Arm-C data exists. New-control rules (§6) freeze with the tag; Arm F needs no blind (it edits
  prose/labels against an already-delivered critic report).
- **Parents:** the TESSERA critic report (delivered 2026-08-03, this session — findings numbered
  1–17, dispositions (a)/(b)/(c); reproduced verbatim as an appendix file
  `2026-08-03_tessera_critic_report.md` committed BEFORE any fold edit, so every fold cites a
  stable finding number) · `2026-08-02_tessera_result.md` + journal · the TESSERA spec §5/§6/§7
  (N4's original definition + A7 CI rule; F-X/F-K families) · PLENUM/LACUNA house rules.
- **Baseline discipline / firewall / no-Modal / quota defaults:** inherited from the TESSERA spec
  §0 verbatim. Base-matrix control mandatory on any new band statistic.
- **Compute cap: 60 GPU-h** (Arm C ≈ 30–40; Arm G's PG2 re-run ≈ 15; the rest CPU/doc). Density
  floors: seeds ≥ 2 on the seventh pair; nothing else cuttable.

## 1. Decisions, hypotheses, falsification

### 1.1 The decisions

- **C1 (seventh pair)** decides whether Arm X's nonzero readings are real against a genuine
  nonzero-width null: TESSERA Result 6 (π0 feature loss) either strengthens materially or dies;
  Result 5's install-emergent gets an honest floor.
- **C2 (N4 patch-back)** decides the spec's own pre-committed fork for π0: "real minority erasure
  term" vs "features unmeasurable through this forward". This wording is currently unadjudicated.
- **C3 (re-based D1)** decides whether Result 3's core-avoidance magnitude survives a same-base
  control — and whether it strengthens (critic's prediction: correctly-based ratio ≈ 0.13–0.26).
- **C5 (PG2 re-measurement)** closes the hole Result 10 opened: PG2's feature cells are UNMEASURED
  since W4 voided; the certified instrument now exists.
- **G** decides whether the map is *actually* consistent and complete-as-claimed (finding 14 shows
  it currently is not) and prices every remaining open cell so "comprehensive" is a checked
  predicate, not a mood.

### 1.2 Hypotheses for the new controls (frozen; each can lose)

| id | hypothesis | killed by |
|---|---|---|
| **H_band-artifact** (C0) | the identity band's [0,0] is a decoder-symmetry artifact: `W_dec[0]−W_dec[1]` ≡ 0 on the banked identity crosscoder | any nonzero entry beyond fp tolerance (then the band is empirical after all and finding 3(a) is rebutted in writing) |
| **H_pi0-loss-real** (C1) | π0's LOST (0.0217/0.0745) exceeds the seventh-pair null band at both sites | π0-LOST inside the seventh-pair band at either site → Result 6 downgraded to within-reference-noise |
| **H_install-emergent-real** (C1) | install-emergent @L14 (0.0087) exceeds the seventh-pair band | inside the band → Result 5 fully retracted to "no measurement above reference noise" |
| **H_pi0-forward-readable** (C2) | π0's reconstruction preserves π0's own battery score within the A7 CI rule | N4 fails on the π0 side → the pre-committed scope-cap language replaces "erasure term" everywhere it appears |
| **H_avoidance-magnitude** (C3) | same-base control ratio < 1.0 on ≥ 30/36 matrices (registered point expectation: 0.13–0.26 median) | median ≥ 1.0 or < 30/36 below 1.0 → Result 3's magnitude claim retracted (the count already carries no information; this would leave Result 3 with nothing) |
| **H_hops-disjoint-below-ft** (C4) | the three lineage hop–hop overlaps sit below the FT–FT reference band (the lead the one-sided A12 hid) | overlaps inside/above the FT reference → the lead dies quietly, recorded |
| **H_pg2-no-new-features** (C5) | the certified crosscoder on PG2 pairs reads emergent within its seventh-pair-style reference band (W9's verdict, now measured with a valid instrument) | emergent above the reference band at both sites → PG2 "no new features" (already re-scoped to W9-only) takes a second, instrument-certified hit; W9 vs crosscoder tension becomes a named open question |
| **H_core-inherited** (C6) | the install write ALSO avoids the untouched core (energy fraction below the matched-random band) AND the core is load-bearing in `gemma-2b` (FUNC-style ppl effect ≫ matched-random) — the core is a pretraining-era lineage invariant | install energy in-core at/above the random band (the install wrote into it → **H_core-settled**: the core is a property of the settled model's children), or base-LM ablation ≈ matched-random (core not load-bearing pre-install), or the correspondence gate VOIDs (b) |

### 1.3 Arm F falsification

Arm F's "hypothesis" is that the fold can be made mechanical. Each finding row in §3 carries an
**acceptance check** a script or grep can evaluate; the arm fails loudly if any check cannot be
made mechanical (that finding is then rebutted in writing instead, with the reason).

## 2. Estimands (new measurements only; all instruments REUSED from TESSERA)

- **C0 `W_dec` read:** max|W_dec[0]−W_dec[1]| over the banked identity crosscoder(s), both sites.
  CPU, free. Terminal either way.
- **C1 seventh pair:** (ft-aokvqa-da, ft-refcoco-seg) — two PG1 siblings, no descent relation —
  A14 setting, 2 seeds × {L9, L14}, same harvest items/shell as TESSERA Arm X. Outputs: emergent
  and LOST fractions per seed → the **reference band** = [min, max] across seeds×sites (+ its own
  shuffle range). Every Arm-X nonzero reading is re-verdicted against this band; the zero-width
  identity band is demoted to a symmetry check (per C0). Latent *counts* reported beside every
  fraction (finding 2).
- **C2 N4 patch-back:** reconstruction-patched forward vs unpatched, π0 side + identity side,
  battery score with item-bootstrap CI per the TESSERA A7 rule (frozen tolerance from that
  amendment, unchanged). Sides: π0 (the adjudicating one) + identity (positive control — must
  pass, else instrument VOID).
- **C3 re-based D1:** bottom-8 increase of [real 24-FT Gram + 2 Haar-rotated π0/π0.5 spectra]
  over the real 24-FT bottom-8, per matrix (36 q/k), CPU from banked spectra; ratio vs the real
  VLA increase, reported BOTH as median-of-ratios and ratio-of-medians, per-matrix seeds derived
  per `invariant_core`'s per-matrix scheme (finding 16's fix applied here).
- **C4 A12 recount:** add the symmetric BELOW-FT-REFERENCE branch; recount all pairs from banked
  `tessera_s_full2` `per_key` + `ft_reference_null`. CPU, zero new measurement.
- **C5 PG2 pairs:** (gemma-2-2b, paligemma2-pt) and (pg2-pt, pg2-mix), A14 setting, 2 seeds ×
  {matched sites — bind exact PG2 layers at freeze}, plus one PG2 sibling reference pair for its
  own band (same construction as C1; PG2 numbers never compared to PG1 numbers — firewall;
  verdict-level only).
- **C6 core lineage-provenance (the inheritance-vs-settlement test):** (a) project the **install
  write** (PG1 − gemma-2b, banked) onto the 26-child untouched core: energy fraction per q/k
  matrix vs the matched-random band (same construction as D1's numerator; CPU from banked
  spectra + weights); (b) **FUNC-style ablation on `gemma-2b` itself** — ablate the core basis
  from the base LM's q/k inputs (text-only forward, wikitext ppl, matched-random + bottom-σ
  controls, the invcore-FUNC instrument verbatim; one GPU forward job ≈ 2 GPU-h); (c)
  **correspondence gate first**: principal angles between the core basis in PG1 coordinates and
  the same construction transported to gemma-2b coordinates — if the bases don't correspond
  beyond the rotation null, (b) is VOID ("same subspace" ill-posed across the hop) and only (a)
  reports.

## 3. Arm F — the fold ledger (every critic finding → fix → mechanical acceptance check)

| # | fix (per the critic's (b) table) | acceptance check |
|---|---|---|
| 1 | Result 6: drop "real minority erasure term" pending C2; add "N4 NOT RUN in TESSERA" to §4 + grid row 9; after C2, insert the adjudicated wording | grep: no "erasure term" without an adjacent N4 citation; grid row 9 contains "N4" |
| 2 | Result 5: headline rewritten ("only pair clearing the band at both sites"); ft-min verdict cell corrected; latent counts printed beside every fraction | table cells match `fraction_verdict` recomputed from banked values; counts present |
| 3 | identity band demoted per C0; Results 5/6 re-verdicted against the C1 reference band | verdict column cites the C1 band, not the identity band |
| 4 | Result 7 + grid row 9: **N3 FIRED**, registered response "halt", run continued — stated with reason; Result 8 gains the same-sign-as-permuted sentence | grep "N3" in grid row 9 = FIRED; Result 8 contains "+0.0337" |
| 5 | Result 8 + grid row 2: "≈0 bits"; journal reason #2 (outcome was public) restored verbatim | grep "≈0 bits" present; "chance is near 1" present |
| 6 | Result 9: headline "high hundreds (±8% band)"; full ladder incl. ranks 2/150/350; rank-2 raw dip + retention>1.0 in §4; the rank-350 robust form carries the claim | ladder in doc == ladder in journal (13 points); no bare "580" in any headline |
| 7 | Result 10: "pre-registered" scoped to Leg 1; decisive-leg assembly disclosed; `NULL_FIRES_MIN` provenance stated; registry-edit ordering violation recorded | all four strings present |
| 8 | Result 3: D1 denominator restated (between-null, conservative) pending C3; median-of-ratios vs ratio-of-medians both printed | both numbers present (0.388 · 0.453) until C3 supersedes |
| 9 | Result 11: shuffle values relabeled; replication count de-duplicated; "independent" dropped where overlapping | grep "shuffle-emergent" on the two values |
| 10 | §2/§5 note: banked `survival_fraction` = 1−emergent (NOT survival); reported rows use 1−LOST; docstring fixed in `tessera_crosscoder.py` | code comment + doc note present |
| 11 | §7: F-K membership accounting (3 of 5 declared members not produced; m held at 5); K2 row gains its family tag in the artifact | sentence present; aggregate patch committed |
| 12 | install-pair mm-forward deviation recorded as a disclosed post-freeze deviation; one sentence in Result 5 | amendment entry exists |
| 13 | A12 lower branch added (C4); Result 4 updated with the recount either way | symmetric branch in `tessera_s_core.py`; recount cited |
| 14 | MAP.md: the three TESSERA probe cells updated (verdict + pointer); TESSERA rows added to RESEARCH_INDEX + README ledger — **only after C1/C2 land and the re-audit passes** | map render pending=0 incl. TESSERA rows; registry rows exist |
| 15 | P3's initial VOID + scale-ladder amendment added to §9; Result 9 gains the "plant gain 0.139 vs real 0.544" clause | both present |
| 16 | Result 3: n_null stated; shared-seed caveat sentence added; C3 uses per-matrix seeds | strings present |
| 17 | Result 3: low-risk-prediction clause added | string present |

Figures **F3/F4/F5** (and F2 if C3 moves Result 3) regenerate after the fold — figures silently
keep pre-critic verdicts otherwise (house rule). The journal appends a dated CRITIC-FOLD section;
nothing is backfilled.

## 4. Arm G — comprehensiveness certification

1. **Consistency gate (mechanical, scripted):** MAP.md ↔ RESEARCH_INDEX ↔ README ledger ↔ result
   docs: every workstream row has its map cells and vice versa; zero `pending`; every VOID carries
   a gate id; every registry number-free (pointers only). Script committed; exit≠0 blocks DONE.
2. **Open-cell census (priced, honest):** one table listing every remaining open/known-weak cell
   with its filler and cost — at minimum: 5C/5D-action savings (PLENUM Arm-3 restart from banked
   units + the LIBERO population decision), the film's step-0 gap, K3's π0.5 no-range readout,
   PG2 feature cells (funded here as C5), the C4 lead if it fires, N4-class behavioral gates as a
   standing requirement for any future feature claim, and the seventh-pair-style reference null as
   a **standing probe** any future crosscoder claim must cite. Also the **core-universality
   ladder** (the untouched-core claim currently rests on 26 children of one checkpoint, 24 of them
   plausibly one Google recipe — "unanimous within one family," NOT "universal"): rung 1 —
   house-trained PG1 fine-tunes (SAV family, banked) IF full-FT (verify unit type first; adapters
   are trivially avoidant), kills the same-recipe confound, ≈ free; rung 2 — C6 (funded here),
   kills same-parent; rung 3 — consensus over house-made Gemma-2 full FTs (deletion/RMU/recovery
   writes, banked, n≈3–5), kills same-generation, ≈ CPU-only; rung 4 — an external model family,
   kills same-family, priced only after rungs 1–3 hold. Census rows are *listed, not funded*
   (except C5 and C6) — this spec's contract is fixing and certifying, not new coverage.
3. **MAP v2 render** with the C1 reference band and the re-verdicted Arm-X cells.

## 5. Controls for the new measurements

| control | gates | FAILURE looks like |
|---|---|---|
| C1 shuffle range on the seventh pair (must fire ≥ the TESSERA floor 0.01) | the reference band is from a live instrument | shuffle ≈ 0 → the pair is degenerate → band VOID, C0/identity reasoning stands alone |
| C2 identity-side N4 (positive control) | patch-back instrument | fails → N4 VOID, Result 6 wording falls back to scope-cap permanently |
| C3 base-matrix + per-matrix-seed nulls | the re-based ratio | base matrices fail the construction → census-only |
| C5 PG2 sibling reference pair | PG2 verdicts read against their own band | reference degenerate → PG2 cells VOID, hole stays open (disclosed) |
| seeds: 2 everywhere new | stability | sign/band flips → reported unstable, no verdict |

## 6. Frozen decision rules (before any Arm-C data)

- C1 band = [min, max] over {2 seeds × 2 sites} per statistic; a TESSERA reading is REAL iff it
  exceeds the band at its own site (paired) — else WITHIN-REFERENCE-NOISE. Applied mechanically to
  all 12 Arm-X cells.
- C2 verdict per the TESSERA A7 CI rule verbatim; π0-side failure ⇒ the scope-cap wording, stated
  in Result 6, the grid, and the registries identically.
- C3 verdict: H_avoidance-magnitude per §1.2; the doc's Result 3 magnitude sentence is replaced by
  the C3 number whichever way it lands.
- C5 verdicts against the PG2 reference band only; cross-lineage comparisons verdict-level.
- No rule from TESSERA is reinterpreted; superseded readings remain visible, labeled.

## 7. Runbook (autonomous, strict order)

1. Commit the critic report verbatim as `2026-08-03_tessera_critic_report.md`; freeze this spec.
2. **C0** (free) → journal. 3. **C4 + C3** (CPU) → journal predictions before unblind.
4. **C1** (GPU, ~7 h) → re-verdict Arm X. 5. **C2** (GPU, ~4 h) → adjudicate Result 6 wording.
6. **Arm F** fold, ledger order, acceptance checks scripted (`tessera_fix_check.py`, NEW) → figures
   regenerate. 7. **C5** (GPU, ~15 h) → PG2 cells. 8. **Arm G**: consistency gate + census + MAP v2.
9. **Re-audit pass (different model, mandatory):** verify each of the 17 findings is folded or
   rebutted (the acceptance-check script's output is its input, not its substitute), spot-check the
   re-verdicted cells against banked artifacts (grant it S3 read access — the first critic ran
   AccessDenied; fix that before dispatch). 10. Registries + verdict memory only after 9.
   Pivots: any Arm-C instrument VOID → the corresponding wording falls to its pre-committed
   fallback (§6); nothing waits idle; the fold never blocks on C5.

## 8. Threats

| threat | bound |
|---|---|
| the seventh pair's band is wide (siblings genuinely share less than assumed) → everything WITHIN-NOISE | that IS the finding — Arm X reduces to instrument-limited, stated; the band is reported with its shuffle range either way |
| fold edits drift from the critic's text | per-finding acceptance checks + the verbatim committed report + the re-audit pass |
| C2 patch-back OOD on π0's degenerate stream | identity-side positive control; VOID branch pre-committed |
| C5 imports PG1 calibration into PG2 | PG2 gets its own sibling reference pair; firewall verdict-level |
| "comprehensive" re-inflates into coverage-pride | Arm G certifies *consistency* and *prices* openness; it funds nothing beyond C5 |

## 9. Prediction grid (filled at unblind)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | C0 max\|W_dec[0]−W_dec[1]\| | ≡0 (artifact proven) / nonzero (rebutted) | | |
| 2 | C1 band + re-verdict of install-emergent, π0-LOST | REAL / WITHIN-NOISE per cell | | |
| 3 | C2 π0-side N4 | readable (erasure wording allowed) / fails (scope-cap) | | |
| 4 | C3 same-base ratio | <1 (magnitude survives; expect 0.13–0.26) / ≥1 (retract) | | |
| 5 | C4 recount | hops BELOW-FT-REFERENCE (lead fires) / not | | |
| 6 | C5 PG2 emergent vs its band | within (no-new-features re-measured) / above | | |
| 6b | C6 install-write energy in the core + base-LM load-bearing | inherited / settled / correspondence-VOID | | |
| 7 | consistency gate exit | 0 required | | |
| 8 | 17/17 findings folded-or-rebutted | required | | |

## 10. Reuse ledger (verify at freeze on `science/tessera`)

All TESSERA modules REUSED (`tessera_x/crosscoder/x_merge/aggregate/s_core/derived/k1_fit/k3` +
`delta_crosscoder`, `lacuna_shell`, battery). NEW: `tessera_fix_check.py` (acceptance checks),
the A12 symmetric branch (edit in `tessera_s_core.py`), the C2 patch-back job (thin: banked
crosscoder + `lacuna_shell` forward), the C3 Gram-rebuild job (thin, CPU), C5 pair entries
(config only). Verified absent at this writing; re-verify at freeze.

## 11. Self-audit vs the 13 principles

1 every new control has a kill (incl. the one that guts Result 3) · 2 §6 rules frozen before
Arm-C data; fold is post-critic remediation, labeled, not blind analysis · 3 the seventh pair IS
the missing achievable null; identity demoted to symmetry check; C2's positive control ·
4 estimands inherit TESSERA's instruments verbatim; bands defined mechanically · 5 no new
discovery/confirmation split needed (controls adjudicate frozen forks) · 6 critic report committed
verbatim pre-fold; acceptance checks scripted; figures regenerate · 7 C2 is an intervention;
C3/C4 censuses labeled · 8 §8 incl. the coverage-pride guard · 9 the re-audit pass is mandatory
and gets S3 access fixed first · 10 WITHIN-NOISE and VOID are reportable terminal states; the
open-cell census prices what stays open · 11 MDE = C0, free and terminal · 12 C1's shuffle-range
preflight; C2's identity side first · 13 ledger above; acceptance checks are themselves code,
committed.
