# TESSERA-FOLLOWUP-FIX — result

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Status: COMPLETE.** Arm F **25/25**, Arm G consistency **7/7**, Arm C reported in full except
> C5 (deferred under AF-5 with its construction named). All 17 critic findings folded or rebutted,
> the different-model re-audit ran and its eight defects are folded, and MAP / RESEARCH_INDEX /
> the README ledger carry TESSERA rows — written last, per spec §3 row 14.
>
> *Superseded status text, kept for provenance:* Arm F is complete (23/25 checks; the 2 open are named below). Arm G's
> consistency gate (5/5) and open-cell census are complete; **its MAP v2 render is done for
> everything except C1's reference band**, which spec §4.3 requires and which needs C1 to land — so
> MAP takes one further pass. Arm C: **C0, C2 (4/4 cells), C4 and the C4-install census are
> complete and reported**, and **C1 and C3 have landed**. Arm C is complete except C5 (deferred,
> AF-5).
> Every row below is recomputed from its artifact. Rows still in flight say so and are never
> inferred from silence.
>
> **The two open acceptance checks, and why:** finding **3** needs C1's sibling reference band to
> re-verdict the Arm-X cells; finding **14** (registries) is gated on the re-audit *and* on C1/C2 by
> spec §3 row 14. Both are blocked, neither is skipped.
>
> Spec: `2026-08-03_tessera_followup_fix_spec.md` (frozen `tessera-fix-freeze-2026-08-03`, spec
> sha256 `67ca8e92b2f5c4eb1f8b77ec92f3fae0bb1f0cee5b0a067d7b2312ea90668df0`, UTC
> 2026-08-03T13:56:48Z). Finding register: `2026-08-03_tessera_critic_report.md`. Parent:
> `2026-08-02_tessera_result.md`. Journal: `2026-07-31_tessera_journal.md`.
>
> **Re-audit status: NOT YET RUN.** Spec §7 step 9 makes a different-model re-audit mandatory before
> registries are written. Finding 14 is therefore deliberately left unfolded.

## 1. Amendments, recorded before the work they govern

| id | what the spec assumed | what is true | response |
|---|---|---|---|
| **AF-1** | the critic's verbatim text would be committed as an appendix | the verbatim report is **not on disk** in any worktree, git history since 2026-08-02, or `outputs/` | a **finding register** reconstructed from the spec's own §3/§1.2, citing the source line per row. Reproducing another model's text from memory would be fabrication and is not done. |
| **AF-2** | C0 reads `max\|W_dec[0]−W_dec[1]\|` from "the banked identity crosscoder" | crosscoder **weights were never banked** — `tessera_x.py` writes `metrics.json` only | read the banked `rel_norm_hist`, a sufficient statistic for the symmetry question that also describes the dictionaries which actually produced Results 5 and 6 |
| **AF-3** | C3 runs "CPU from banked spectra" | **spectra are not banked** either | re-stream the 26 units over q/k only (36 matrices), skipping the overlap sweep; the REAL increase is still read from the banked artifact and never recomputed |
| **AF-4** | A7 gates the π0-side patch-back | A7 is **unfailable on π0** — its battery is already at chance, so a patched score cannot fall below its own CI | a **destroyed patch** (row-shuffled reconstruction) must land outside the CI before any A7 verdict is read; else `VOID-NO-RANGE`. **This fired: see FIX-5.** |
| **AF-6** | — (my own defect, found by self-inspection before reporting) | `tessera_c2.py:160-161` stacked `[flat, flat]`, making `pair[:, slot] = flat` a **no-op** — the encode saw a self-paired input, not `[before, after]` | the patched object is therefore **not** the paired reconstruction `fvu` measures, so the banked `fvu = 0.008` does **not** describe it; the "FVU 0.008 costs 25% of VQA" claim is unsupported and **not made**. Both C2 verdicts survive for reasons independent of the reconstruction object. Fixed in the job for future runs; the banked result is labelled |

**Disclosure:** C0 ran before the freeze tag was cut. Its decision rule is verbatim from the
user-authored spec §1.2 and unchanged; the tag precedes C1/C2/C3/C4/C5.

## 2. Results

### FIX-1. `H_band-artifact` is REBUTTED — and the identity band is still not a usable null, for a stricter reason.

| pair | nonzero bins | r range | reach from 0.5 | ÷ 0.40 needed to score | can reach a cut |
|---|---|---|---|---|---|
| **identity** (4 seeds) | **2** | **[0.48, 0.52]** | **0.0200** | **0.05** | **no** |
| π0 | 40–42 | [0.04, 0.88] | 0.4600 | 1.15 | yes |
| install | 40–42 | [0.10, 0.94] | 0.4400 | 1.10 | yes |
| π0.5 | 40–41 | [0.10, 0.92] | 0.40–0.42 | 1.00–1.05 | L14 |
| ft-max | 32–39 | [0.10, 0.88] | 0.34–0.40 | 0.85–1.00 | no |
| ft-min | 38–40 | [0.12, 0.92] | 0.38–0.42 | 0.95–1.05 | L9 |

The identity decoder halves are **not** identical — two nonzero bins — so finding 3's stated
mechanism is rebutted in writing. The conclusion survives by something stricter: identity's entire
live population sits within **±0.02 of r = 0.5** and would need to reach **0.40** to touch either
classification cut. Its [0,0] band is a property of the dictionary, not evidence about model pairs.

**What this does and does not cost Result 6.** Identity's zero is uninformative. The five *sibling*
zeros are not — install, π0.5, ft-max and ft-min all span 32–42 bins with reach 0.34–0.46 and score
exactly 0.0000 anyway. So the warrant "clears the identity band" is wrong while the evidence "five
comparable pairs score exactly zero and π0 does not" stands. C1 supplies the band that can fail.
*Source: `results/tessera_c0`.*

### FIX-2. A12 was one-sided, and it mislabelled 294 of 702 cells as the opposite of what they are.

The demotion tested `not beats_ft_ref` — `overlap ≤ p97.5`. **A cell below the reference's p2.5
satisfies that too**, so every such cell was labelled ENERGY-ALIGNED ("inside the unrelated-FT
reference") while sitting below that band.

| pair | hop–hop | n | **BELOW-FT-REFERENCE** | fraction (chance 0.025) | above |
|---|---|---|---|---|---|
| pi0~pi05 | ✓ | 126 | **79** | **0.627** | 0 |
| install~pi05 | ✓ | 126 | **71** | **0.563** | 0 |
| install~pi0 | ✓ | 126 | **63** | **0.500** | 0 |
| pi05~ft24 | | 108 | 40 | 0.370 | 0 |
| pi0~ft24 | | 108 | 26 | 0.241 | 0 |
| install~ft24 | | 108 | 15 | 0.139 | 6 |
| **total** | | **702** | **294** | **0.419** | 6 |

`H_hops-disjoint-below-ft` **FIRES**: 213/378 hop–hop cells, 20–25× chance. The *arithmetic* — 294
of 702 cells sit below a band they were labelled as being inside — stands.

**The interpretation does not, and the confound is now MEASURED rather than hypothesised.** The
re-audit (B9) named write flatness as a competing mechanism and I recorded it as untestable because
per-unit spectra are unbanked. That was wrong: `cleave_core.mechanism_census`'s `energy ÷
chance_floor` is banked on both sides — QUORUM over 18 PG1 FT donors, TESSERA's own K4 over π0/π0.5 —
and a 126-matrix census (`tessera_c4_install`) supplied the third hop.

| unit | concentration @ r=20 (1.0 = isotropic) |
|---|---|
| π0.5 | **1.5530** — below all 18 FT donors at every rank |
| install | 1.6301 |
| π0 | 1.8072 |
| FT donors, median (n=18) | **2.3716** |

**All three hop writes are flatter than the fine-tune family**, which is exactly the condition under
which a magnitude-free top-64 overlap is depressed for hop pairs with no avoidance at all.

**But flatness explains the main effect only.** I predicted install would be the *most* concentrated
hop (its pairs are the minima of both classes); it is the **middle**, and the flatness ordering
mismatches the observed ordering in **both** classes:

| | flatness predicts | observed | match |
|---|---|---|---|
| dose gradient | 2 hops > 1 > 0 | 0.563 > 0.250 > 0.025 | **✓** |
| hop~hop | install~pi05 > pi0~pi05 > install~pi0 | pi0~pi05 > install~pi05 > install~pi0 | ✗ |
| hop~ft | pi05 > install > pi0 | pi05 > pi0 > install | ✗ |

**Settled position: the main effect is confounded, the within-class residual is open.** "The lineage
writes avoid each other more than unrelated training does" is **NOT SUPPORTED**. The residual is not
evidence for it either — no mechanism has been fitted to that ordering.

**Prediction scored:** direction, ordering and the `~ft24` contrast were all predicted correctly and
recorded before the recount; the **magnitude was not** — I predicted a minority per pair and it is a
majority on all three. Exploratory census over banked numbers, not in a BH family. *Source:
`results/tessera_c4`; symmetric branch now in `tessera_s_core.py`.*

### FIX-3. Arm F: 15 of 17 findings folded, from a baseline of 0/17.

`tessera_fix_check.py` evaluates one mechanical check per finding against the **files**, and the two
unfolded findings are blocked for stated reasons, not skipped: **3** needs C1's reference band,
**14** is gated on the re-audit per runbook step 10.

**The checker's own first run was the failure mode it exists to catch.** Three of three baseline
passes were spurious — an unscoped check matched "TESSERA" inside the W4 re-scope row, "m=5"
anywhere in the document, and "overlap" from Result 4's title. Checks are now section-scoped and
read artifacts rather than the sources that emit them. A check that passes before the fix is
worthless.

The corrections that change what TESSERA claims:

- **N3 FIRED and the run continued (finding 4).** The frozen spec's threats table reads *"permuted
  labels score like real → pipeline leak, halt"*. Permuted **+0.0337** against real **+0.0410** is
  82%. K1 is now stated as **INSTRUMENT-SUSPECT**, not a null result about curvature.
- **K2 is ≈0 bits, not ~1 (finding 5).** The outcome — π0 more damaged than π0.5 on every faculty —
  was already public in LACUNA before the seal was written.
- **"Erasure" is unlicensed (finding 1).** N4 was never run in TESSERA; the licensed description is
  *present-but-largely-unread, with a minority before-only population of undetermined origin*.
- **Result 9's headline is a band, not a point (finding 6).** The ladder dips to 0.941 at rank 2 and
  exceeds 1.0 at ranks 3/150/350; a crossing from a ±8% curve is not precise to three digits.
- **Latent counts reframe Result 5 (finding 2).** Install's emergent fractions are **6 and 25
  latents**; ft-min's 0.0001 is **one latent** of 7615.

### FIX-4. Arm G consistency gate: 5/5 — after two of its own checks were found wrong.

| id | check | result |
|---|---|---|
| G1 | registry rows point at docs that exist | PASS |
| G2 | every registry workstream appears in the README ledger | PASS |
| G3 | MAP.md declares `pending = 0` | PASS |
| G4 | every MAP VOID carries a gate id | PASS |
| G5 | no bare numeric result in a registry row without a pointer | PASS |

G1 and G2 failed on their first run **because the checker was wrong** — G1 globbed
`{prereg,journal,result}.md` literally (10 of 10 "missing" files were brace patterns) and G2 did not
understand `W1–W15` range notation. Both fixed.

G2's remaining five were **real**: `GATE3` (a DEAD practical verdict — cheap-backbone reuse),
`XGEN-FPERP`, `invariant_core-TRIV` (the triviality control for the very subspace TESSERA Result 3
measures), and the `N5`/`N5c` escalation chain each had a registry row and no ledger coverage. Added
with pointers. *Source: `results/tessera_consistency`.*

### FIX-5. C2 (L9): the range guard converted a false PASS into a VOID, and the positive control FAILED — so N4 is void and Result 6's scope-cap is permanent.

*Source: `results/tessera_c2`, exit 0, vqav2, n = 400. **Complete — all four cells.***

| side | unpatched | 95% CI | recon patch | destroyed patch | range verified | verdict |
|---|---|---|---|---|---|---|
| **L9 / pg1** (positive control) | 0.5675 | [0.5241, 0.6117] | **0.4250** — outside | 0.0008 — outside | ✓ | **FAIL** |
| **L14 / pg1** (positive control) | 0.5675 | [0.5241, 0.6117] | **0.4725** — outside | 0.0100 — outside | ✓ | **FAIL** |
| **L9 / π0** (adjudicating) | **0.0000** | **[0.0000, 0.0000]** | 0.0000 — inside | **0.0000 — inside** | ✗ | **VOID-NO-RANGE** |
| **L14 / π0** (adjudicating) | **0.0000** | **[0.0000, 0.0000]** | 0.0000 — inside | **0.0000 — inside** | ✗ | **VOID-NO-RANGE** |

**Unanimous: 2/2 controls FAIL, 2/2 π0 cells VOID-NO-RANGE.** Frozen overall verdict:
`INSTRUMENT-VOID — the identity-side positive control did not pass`; `H_pi0-forward-readable`
**NOT SUPPORTED**; wording: *"'erasure' remains UNLICENSED and the scope-cap wording stands."*

*One observation worth keeping:* the reconstruction patch costs less at L14 (0.5675 → 0.4725) than at
L9 (→ 0.4250), so patch damage falls with depth — but both clear the CI by far more than its ±0.044
width, so the gate fails at both sites regardless.

**AF-4 was load-bearing, at both sites.** π0's unpatched VQA is exactly 0.0000 with a **zero-width CI** at L9 and L14 alike. The
reconstruction patch reads 0.0000 and lands inside it — **under A7 as frozen that is a PASS**, and it
would have licensed the erasure wording. The destroyed patch also reads 0.0000, proving the metric
cannot move on this side at all. The guard, written before the data, turned a false PASS into an
honest VOID.

**The positive control failed, which voids the instrument.** Spec §5: *"identity-side N4 fails → N4
VOID, Result 6 wording falls back to scope-cap permanently."* Patching PG1's own reconstruction into
PG1's forward costs 0.5675 → 0.4250, far outside a ±0.044 CI. So **Result 6's scope-cap wording is
permanent, not provisional** — "erasure" is not licensed by anything, and C2 cannot license it. This
is the pre-committed fallback, reached by the pre-committed route.

*Not claimed:* that a near-perfect reconstruction costs a quarter of VQA. See **AF-6** — the object
patched is not the one `fvu` measured, so that reading is unsupported.

### FIX-6. C3: the denominator was wrong and the correct control gives the same answer to 0.0003.

*Source: `results/tessera_c3b`, exit 0, 36/36 q/k matrices, 100 draws each, per-**matrix** Haar seeds
(finding 16), rebuilt-`G24` assert at rel < 1e-6 on every matrix.*

| | median-of-ratios | ratio-of-medians | below 1.0 |
|---|---|---|---|
| D1, between-null denominator (superseded) | 0.3880 | 0.453 | 36/36 |
| **C3, same-base control** | **0.3883** | 0.4968 | **36/36** |

Finding 8 was correct in principle: D1's denominator differenced two independently-drawn nulls,
re-randomising the 24 shared units between its terms instead of holding the real base fixed. C3 holds
`G24_real` fixed and randomises only the two VLA orientations. **The corrected control moves the
headline by three ten-thousandths.** `H_avoidance-magnitude` **SURVIVES** (median < 1.0 ∧ ≥30/36
below; observed 36/36, spread 0.013–0.732).

**The registered point expectation missed.** This spec predicted the corrected ratio at **0.13–0.26** —
that the proper control would reveal *more* avoidance. It reveals the same amount. Recorded rather
than dropped: a pre-registered expectation that misses is evidence about the predictor, and deleting
it defeats the purpose of having written it down.

*What this is worth.* A real methodological defect whose repair confirms the original number. That is
only a meaningful sentence because the repair was actually run — "the correction would not have
changed anything" is not knowable in advance, and finding 8 was right to demand it.

### FIX-7. C1: Arm X gets a band that can fail, and both pre-committed hypotheses hold.

*Source: `results/tessera_c1_sibling`, exit 0 — `(ft-aokvqa-da, ft-refcoco-seg)`, two PG1 siblings
with no descent relation, 2 seeds × {L9, L14} at the A14 setting, same harvest and shell as Arm X.*

| statistic | band @ L9 | band @ L14 |
|---|---|---|
| emergent | [0.0, 0.00014] | [0.0, 0.0] |
| LOST | [0.0, 0.0] | [0.0, 0.00028] |

**A measured zero, not a structural one** — the distinction C0 forced, checked both ways at both
sites: the pair's own shuffle fires (emergent 0.1994/0.1992 @L9, 0.2076/0.2004 @L14; LOST
0.1270/0.1271 @L9, 0.3064/0.3190 @L14), and its live relative-norm distribution spans **38–41 bins
with reach 0.40–0.42** against the 0.40 a cut demands. Identity spans 2 bins with reach 0.02.

**Re-verdict (frozen §6 rule, paired-at-site): 5 of 20 cells REAL.**

| cell | measured | band @ site | verdict |
|---|---|---|---|
| π0 LOST @L9 | 0.0217 | [0.0, 0.0] | **REAL** |
| π0 LOST @L14 | 0.0745 | [0.0, 0.00028] | **REAL** |
| install emergent @L9 | 0.0013 | [0.0, 0.00014] | **REAL** |
| install emergent @L14 | 0.0087 | [0.0, 0.0] | **REAL** |
| π0.5 emergent @L14 | 0.0006 | [0.0, 0.0] | **REAL** |
| the other 15 | — | — | WITHIN-REFERENCE-NOISE |

`H_pi0-loss-real` **SUPPORTED** · `H_install-emergent-real` **SUPPORTED**.

**Both could have gone the other way and the consequences were written down first**: π0's LOST inside
the band at *either* site would have downgraded Result 6 to within-reference-noise; install's
emergent inside it would have retracted Result 5 entirely. Neither fired.

*What changed is the warrant, not the numbers.* Arm X's readings are unchanged; what they are read
against is now a pair of real, differently-trained models rather than a band that could not have
reported anything else.

## 3. Open-cell census — priced, and listed rather than funded

Spec §4.2. "Comprehensive" means the open cells are *named and costed*, not that they are closed.
Only C5 is funded by this spec.

| open cell | why it is open | what would fill it | cost |
|---|---|---|---|
| **PG2 feature cells** | W4 is INSTRUMENT-VOID (TESSERA Result 10), so PG2's emergent/lost fractions are **unmeasured**, not zero | **AF-5:** only ONE PG2 3b fine-tune is released (`ft-docci-448`), so the spec's "sibling reference pair, same construction as C1" is not constructible as written. The pair that works is `(mix-224, ft-docci-448)` — both adaptations of `pt` — with each unit's **decoder** installed into one fixed `pt-224` shell to restore token-for-token pairing. Needs a PG2 swap-shell port first (`lacuna_shell`/`plenum_units` are bound to PG1's key layout) | ~15 GPU-h **+ the PG2 shell port**; deferred rather than run against a band that cannot fail |
| **5C/5D-action** | PLENUM Arm-3 never ran the action-expert arm; U3/U4 are buildable and banked | restart from the banked units; requires the LIBERO population decision first | ~20 GPU-h + a blocked design decision |
| **LIBERO suite population** | `HuggingFaceVLA/libero` is combined; a suite-scoped training population is inexpressible from the dataset (suite lives in the ENV) | re-derive suite labels from the environment, or accept a combined population and say so | design decision, not compute |
| **the film's step-0 gap** | `lacuna_units/U3` is PG1 bit-exactly, so the map's `u3` cells describe the initialisation, not the endpoint (TESSERA Result 1) | census the trained U3 at every checkpoint against PG1, not against its own step-512 | ~2 CPU-h |
| **K3's π0.5 readout** | `gain_full` 0.0687 < MIN_GAIN_FULL 0.08 — no range, so no n\* | a readout with range on π0.5, or a scale ladder as P3 used | ~4 GPU-h |
| **C4's interpretation** | the arithmetic stands (294/702 mislabelled), but "the lineage writes avoid each other" is **NOT established** — the effect is monotone in the *number of hop writes per pair* (2→0.50–0.63, 1→0.14–0.37, 0→0.025), the signature of a per-write property, not a pairwise relation | **the discriminating measurement**: per-unit effective rank / srank of the hop writes vs the 24 FT writes at the same matrices. Needs the per-unit spectra AF-3 shows are unbanked — bank them during any future Arm-S run (they are computed and discarded today, exactly like the shuffle-LOST field) | ~4 CPU-h **if spectra are banked**; a full Arm-S re-stream (~18 h) if not |
| **core universality** | Result 3's untouched core rests on **26 children of one checkpoint, 24 of them plausibly one Google recipe** — "unanimous within one family", not universal | a **four-rung ladder**, registered separately in `2026-08-03_core_provenance_addendum_spec.md` (tag `core-provenance-freeze-2026-08-03`) — **not a FIX-program item**: (1) house-trained PG1 full-FTs, kills same-recipe, *verify unit type first, adapters are trivially avoidant*; (2) C6, kills same-parent; (3) house-made Gemma-2 full-FTs, kills same-generation; (4) an external family, kills same-family | rung 1 ≈free · rung 2 funded **by the addendum** · rung 3 CPU-only · rung 4 priced only after 1–3 hold |
| **C4 as a causal claim** | even with the confound excluded, C4 is a census with no intervention behind it | does forcing a hop's write INTO the FT-shared subspace change what it preserves? | ~10 GPU-h |
| **N4-class behavioural gates** | Arm X shipped its feature claims with no patch-back | **standing requirement**: no future feature claim in this program ships without one | policy, not compute |
| **the sibling reference null** | Arm X read everything against a band that cannot be nonzero | **standing probe**: every future crosscoder claim cites a nonzero-width reference pair | policy, not compute |

## 3b. The label-drift catalogue — every claim in this program that outran its evidence

I have been quoting a running tally of these in prose. A tally without an enumeration behind it is
the same defect it describes, so here is the enumeration. **Class** is what actually went wrong;
**caught by** is what surfaced it.

| # | where | what it asserted | what was true | class | caught by |
|---|---|---|---|---|---|
| 1 | `tessera_x.py` `hyperparams.steps` | trained at 4000/1e-4 | trained at 20000/1e-3 | wrong field recorded | reading the artifact against the log |
| 2 | Arm X cell schema | — | shuffle `lost_fraction` computed then discarded | quantity not persisted | schema audit |
| 3 | Arm X cell schema | — | LOST never scored against the identity band either | verdict never computed | the same audit |
| 4 | my journal prediction | shuffle null is the test | identity band is the frozen null | wrong null named | re-reading the frozen rule |
| 5 | my journal prediction | shuffle-LOST tracks shuffle-emergent | true for identity (1.03), false for π0 (14.6) | premise false by 14× | the measurement |
| 6 | F4 caption + my reporting | "six of seven units" | 5 of 6 pairs, 10 of 12 cells | miscount | regenerating the figure |
| 7 | W4 (PG2, prior WS) | "no new features" | the null could not fire (0.000–0.0002) | unfailable gate | the pre-registered read |
| 8 | `tessera_fix_check` baseline | 3/17 folded | all three matched unrelated text | unscoped string match | baselining before the fold |
| 9 | consistency gate G1 | 10 docs missing | brace patterns, not filenames | checker wrong | first honest run |
| 10 | consistency gate G2 | 9 workstreams absent | range notation `W1–W15` | checker wrong | first honest run |
| 11 | 5 result headings | pre-critic claims | bodies already retracted them | heading/body desync | post-fold sweep |
| 12 | 3 figure titles (F3/F6/F7) | pre-critic verdicts | superseded by the fold | artifact desync | post-fold sweep |
| 13 | F7 denominator | 700 cells | 702 — dropped the ANTI cells | silent undercount | post-fold sweep |
| 14 | §11 grid rows 1, 6, 8 | bare `H_nothing-still`, `0.388×`, `580` | all three retracted in-body | summary not in check scope | **re-audit** |
| 15 | §8 IFF bar | "minority-erasure", "one bit" | unlicensed; ≈0 bits | summary not in check scope | **re-audit** |
| 16 | Result 4 | Haar p97.5 = 0.0325 | 0.032660 — 0.0325 is the SMOKE run | smoke value quoted as frozen | **re-audit** |
| 17 | Result 10 | shuffle range 0.030–0.272 | 0.02834–0.27214 | imprecise recompute | **re-audit** |
| 18 | Result 10 | cites `results/tessera_w4_audit` | nothing at that path | broken citation | **re-audit** |
| 19 | MAP.md headline | `pending = 0` | 3 rows carried the pending glyph | claim vs. count | **re-audit** |
| 20 | consistency gate G3 | passed | matched the headline, never counted glyphs | checker read a claim | **re-audit** |
| 21 | Result 4 / C4 | "the lineage writes avoid each other" | hop writes measured **less concentrated** than FT writes at every rank; one per-write property reproduces all six per-pair fractions | interpretation outran data → **RETRACTED** | re-audit's mechanism + banked censuses |
| 22 | my own verification script | catalogue has 29 rows vs a prose claim of 21 | 21, contiguous — the regex also matched the §4 grid's numbered rows | unscoped string match | making it disagree with a hand count |
| 23 | `tessera_c2.py:160-161` | the patch is "the crosscoder's reconstruction of this side" | `pair[:, slot] = flat` is a **no-op**; the encode saw a self-paired input, so banked `fvu` does not describe the patched object | wrong object patched | reading my own code before writing the claim |
| 24 | Result 4 + fix doc (twice) | the confound is "unmeasurable — spectra not banked" | `mechanism_census`'s energy÷floor **is** banked on both sides (QUORUM 18 FT donors, K4's π0/π0.5) | **accepted an "unmeasurable" verdict without checking what else measures it** | testing it instead of repeating it |
| 25 | Result 4, my own retraction | "one per-write property reproduces **all six** per-pair values" | it reproduces the **between**-class dose gradient only; the within-class ordering mismatches in both classes | over-retraction — a correction that outran its evidence | censusing `install` to test my own prediction |
| 26 | fix doc | cites `results/tessera_consistency` | the gate's output was written locally and never synced to S3 | broken citation (same class as #18) | a full sweep of every cited S3 prefix |
| 27 | my S3-resolution sweep (twice) | 3 prefixes "BROKEN", then 5 | 0 — v1 appended a trailing slash, turning legitimate *prefix* citations into directory lookups (`plenum_fc` matches 23 objects); v2 matched any `results/X`, including the **Modal** volume path | checker wrong about what it checks | making it disagree with a manual `aws s3 ls` |
| 28 | the FIX spec copy I froze | it was the contract | the source was amended 23 min later with **C6** and the universality ladder; I never re-checked | **a frozen copy treated as the live document** | the director asking whether C6 had been added |
| 29 | `2026-07-31_tessera_program_spec.md` | executor and source agree | they had differed since 2026-08-01, undisclosed — executor newer, carrying amendments A1–A14; source a stale draft with no §15 at all | same class as #28, opposite direction | **G8, the check written for #28**, on its first run |
| 30 | my own reporting, this session | "twenty-nine catalogued defects" | the catalogue table held **27**; #28 and #29 existed only in the journal | a count asserted ahead of its artifact | reading the table instead of repeating the number |

**Thirty.** Entries 26–27 arrived from one sweep: a real broken citation of mine, and *two false
alarms from the checker written to find it.* Entries **28–30** arrived from the spec fork: the
director's catch, the older drift **G8** then found unaided, and — #30 — my having quoted "29" in
conversation while the table still read 27, which is the identical defect one level out.

**Not one of them was a wrong measurement.** Entries 1–23 are a label, a scope, a count, a
citation, or an interpretation. **Entry 24 is a different class:** a *reason-not-to-look*
accepted without examination, while the discriminating number sat in a sibling workstream's
artifact. **Entry 25 is a third:** an over-correction. Having found that I had overclaimed, I
retracted past what the evidence supported — and only a test I ran against my own retraction caught
it.

Nineteen were mine; nine of those were written *after* I already knew the correct claim.

**Checkers have now been wrong in both directions**: the Arm F baseline reported three false
PASSES (#8), and G1 (#9), G2 (#10), the catalogue counter (#22) and the S3 sweep (#27) reported
false FAILURES. A checker is not a source of truth — it is another artifact with the same disease,
and the only thing that has reliably caught it is **making it disagree with something countable by
hand.**

**The three classes that recur, and what actually stops each:**

1. **A statistic that cannot report one of its outcomes** (#7, #19, #20, and — from TESSERA proper —
   the Haar-only overlap null, the identity band, and A12's upper-only branch). *Stopped by:* naming
   the observation that would make it report FAILURE, before banking it. Every null in this fix now
   carries a range check (C1's shuffle gate, C2's destroyed patch, C0's reach ratio).
2. **A check whose scope excludes where the claim lives** (#8, #9, #10, #14, #15, #20). *Stopped by:*
   baselining the checker on the unfixed state — it must fail before it can mean anything — and
   scoping it to read the artifact rather than prose about the artifact.
3. **A summary that drifts from the body it summarises** (#11, #12, #13, #14, #15, #22). *Stopped by:*
   regenerating every derived surface after a fold, and computing counts in the renderer instead of
   typing them.
4. **A reason-not-to-look, accepted rather than tested** (#24, and #23 is its near neighbour —
   an assumption about my own code, unread). *Stopped by:* treating "unmeasurable" as a claim that
   needs its own check. The question is never "can I measure X with the instrument I reached for" but
   "does anything already banked measure the same thing".
5. **An over-correction** (#25). *Stopped by:* holding a retraction to the same bar as the claim it
   replaces. Finding that I had overclaimed created pressure to retract hard, and the retraction
   asserted more than the data showed. The fix was to give the correction its own falsifiable
   prediction and run it.

*The measurements have been right throughout. What fails is the layer of labels on top of them, and
it fails at every level that has one — field, cell, verdict, heading, figure, grid, summary, map.*

## 4. Prediction grid (spec §9)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | C0 identity-band symmetry | artifact / rebutted | 2 nonzero bins; reach 0.02 vs 0.40 needed | **REBUTTED**, band still unusable |
| 2 | C1 band + re-verdict | REAL / WITHIN-NOISE per cell | band emergent [0, 0.00014]/[0, 0]; LOST [0, 0]/[0, 0.00028]; **5/20 cells REAL** | **`H_pi0-loss-real` and `H_install-emergent-real` both SUPPORTED** |
| 3 | C2 π0-side N4 | readable / scope-cap | **all 4 cells**: π0 VOID-NO-RANGE ×2 (unpatched 0.0000, zero-width CI); identity control FAIL ×2 (0.5675→0.4250 @L9, →0.4725 @L14) | **N4 INSTRUMENT-VOID → scope-cap wording PERMANENT** |
| 4 | C3 same-base ratio | <1 survives / ≥1 retract | **0.3883** median-of-ratios, 36/36 below 1.0; superseded D1 figure 0.3880 — agree to 0.0003. Registered expectation 0.13–0.26 **missed** | **SURVIVES** |
| 5 | C4 recount | lead fires / not | 213/378 hop–hop below FT-ref (chance 0.025) | **FIRES** (arithmetic) |
| 5b | C4 interpretation vs the flatness confound | avoidance / confounded | all 3 hops less concentrated than the FT family (1.55–1.81 vs 2.37); explains the dose gradient, **not** the within-class ordering; my install prediction was **wrong** (1.6301, the middle) | **avoidance NOT SUPPORTED; residual open** |
| 6 | C5 PG2 emergent | within / above its band | NOT RUN — **AF-5**: only one PG2 3b fine-tune exists, so the spec's sibling reference pair is not constructible as written | **DEFERRED with the construction named** |
| 7 | consistency gate exit | 0 required | **7/7** — G6 and G7 added during the fold (every cited S3 prefix resolves; every cited artifact is banked in-repo) | **PASS** |
| 8 | 17/17 folded-or-rebutted | required | **25/25 acceptance checks** — the original 17 plus 8 added during the fold (heading desync, §11 grid rows 1/6/8, the §8 IFF bar, the C4 confound, the catalogue's own count) | **PASS** |
