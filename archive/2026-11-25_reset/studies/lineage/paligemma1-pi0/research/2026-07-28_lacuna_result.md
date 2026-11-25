# LACUNA — result

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **Status: Arms 1 and 2 COMPLETE. Arm 3 VOID-by-budget (F0 only).** Every number in §5–§6 is
> rendered by `scripts/lacuna_tables.py` straight from the banked artifacts — no value in this
> document is typed by hand. Headline = the **confirmation half**. Regenerate with:
> `python scripts/lacuna_tables.py --agg <lacuna_agg_final/metrics.json> --bytes <lacuna_a2_merged>
> --geom <lacuna_a2_geom2> --half confirmation`.

Spec: [`2026-07-27_lacuna_program_spec.md`](2026-07-27_lacuna_program_spec.md) · sha256
`9964d5d616f99da83873ce3d72d89bb3590b52e975bc9ffb5934dd35e6ac6214` · frozen 2026-07-28T00:12:34Z
on `science/lacuna` @ `c97f7b2`, tag `lacuna-freeze-program-2026-07-28`.
Journal: [`2026-07-28_lacuna_journal.md`](2026-07-28_lacuna_journal.md).

**Artifacts** (S3 `s3://pg-lineage-769063704696/results/`): `lacuna_agg_final` (the analysis every
number here comes from) · `lacuna_ladder_ref` + `lacuna_ladder_pol` (the mm ladder, both L40S) ·
`lacuna_text_{a,b,c,d}` (the text ladder, all A10G) · `lacuna_mmcloze` (forced-choice, post-hoc) ·
`lacuna_a2_merged` (census 2a/2b/2c+control/2e/2f) · `lacuna_a2_geom2` (2d v2) ·
`lacuna_preflight` (gates + controls) · `lacuna_offline` (G0) · `lacuna_a3_f0b` (Arm-3 F0) ·
`lacuna_figs2` (F1–F4). Arm-3 units: `s3://…/weights/lacuna_units/{U3,U4}`.
Figures F1–F4 are PNG+PDF under `lacuna_figs2/out/`; **F5 is absent by construction** — Arm 3 has no
cells to plot.

---

## 1. The question

The program's mission sentence — *what changes and what is preserved as we fine-tune
production-grade models* — was audited on 2026-07-27 as a hop × axis matrix over
`gemma-2b → paligemma-3b-pt-224 (PG1) → π0 / π0.5`. The audit found the coverage lopsided: the
*preserved / destroyed* half of the sentence is deep on the text axis, and the *changed / installed*
half is nearly empty. In particular:

- nobody had asked whether the VLA hop consumed the **multimodal** capability (cells 5C/5D-mm) —
  every deployed-policy readout to date is text;
- the install contrast `gemma-2b → PG1` had **no pre-point** (cell 5A) — PG1's VQA number was a
  level, not a contrast;
- the cloze readout, the one that distinguishes *content* from *letter-readout*, **skipped PG1**
  (cell 4A-cloze), so the deployed policies had never been scored against the stage they came from;
- the **vision tower** was planned as an axis on day one and never measured (cells 8A–8D);
- control was never measured **on-chain** (cells 5C/5D-action) — only an off-chain finetune point.

LACUNA fills every fundable cell in one program and documents an explicit unblock gate for each one
it declines.

## 2. Setup

**The measured object is the lineage map itself.** Three arms:

**Arm 1 — THE LADDER.** One shell (the PG1 VLM architecture, eager attention, one processor, one
prompt per task, greedy decode), one battery, every lineage stage. Rows:

| row | what it is | role |
|---|---|---|
| R1 | `gemma-2b`, question-only text forward | the pure language prior |
| R2 | STITCH-0: SigLIP-so400m release + Frobenius-matched **random** projector + `gemma-2b` decoder (2 seeds) | the install pre-point |
| R3 | PG1 native-in-shell | **CEILING** + shell identity |
| R4 / R5 | π0 / π0.5 re-shelled (vision tower + projector + 18L LM + own tied `lm_head`) | the unknown |
| R4b / R5b | the same policy VLM under PG1's embedding table | the interface control |
| R6 | PG1 LM + per-matrix Frobenius-matched Gaussian ΔW of the **PG1→π0** hop | **FLOOR** (achievable damage) |
| R6′ | the same, matched to the **PG1→π0.5** hop | post-freeze sensitivity floor |
| R7 | PG1 LM matrices → std-matched Gaussian | scale zero (ordering check) |

Battery: VQAv2 soft accuracy, COCO CIDEr-D, TextVQA ANLS, RefCOCO acc@0.5 IoU — every multimodal
row run **paired {real image, gray-128 image}** on identical items in identical order — plus the
text battery (MMLU-MCQ letters, MMLU cloze content, read-from-passage, wikitext ppl) through the
own-embed / swap-back text shell.

Readout: **S = (score − FLOOR)/(CEILING − FLOOR)**, item-paired bootstrap, and
**Δ_perception = acc(real) − acc(gray)**, paired per item. Δ_perception is the discriminator the
text program never had: it separates *the capability is gone* from *the re-shell forward is OOD*,
because it asks whether image information still **flows** regardless of how much task score
survives.

**Arm 2 — the weight/geometry census** (cached weights, mostly CPU): the vision tower byte-compare
across the VLA hop and its subspace profile against an analytic matched-rotation null (2a); PG1's
vision tower against the SigLIP release (2b, assumption-gated exploratory); the `gemma-2b → PG1` LM
ΔW rank/depth profile against a Frobenius-matched random-ΔW band (2c); text-geometry preservation
across the install (2d); the VLA-hop raw-ΔW census (2e, exploratory, every out-of-span number
labelled RAW); and the embedding-table census (2f).

**Arm 3 — CONTROL-SAV**: LIBERO-Spatial savings for U1 π0, U2 π0.5, U3 PG1-backbone + fresh action
expert, U4 random-init VLM + fresh expert, fine-tuned through lerobot's own harness at two nested
budget points × 2 seeds, gated by an F0 feasibility preflight with pre-registered pivots.

## 3. Method — what makes each number interpretable

- **One shell, verified.** G2 requires the shell to reproduce the invcore-FUNC blank-image wikitext
  ppl anchor digit-exactly on every model load; P1 requires the July multimodal collateral read and
  the LACUNA ladder read to agree on the same items in the same job.
- **Every floor has a ceiling.** R6 is the achievable-damage floor and R3 the ceiling; the null band
  θ_null is the S a floor row scores *against itself* (split-half), and it carries a saturation
  guard — if θ_null swallows the retained band, the labels VOID rather than report.
- **Gates before flags.** G1 → G2 → G3 (per-task power) → G4 (does the shell read the image at all)
  → labels → G5 (the pre-committed scope cap) → BH. Status flags are computed last, mechanically.
- **Discovery / confirmation.** Every item is assigned by the parity of its full content hash;
  all tuning happens on the discovery half and control rows, and the confirmation half is scored
  once.
- **Controls that can fail.** N1 (the floor must bite), N2 (scale zero must sit below the floor),
  N3 (the random projector must not leak), S1 (answer permutation must collapse every scorer),
  S2 (caption permutation must collapse CIDEr), G (the gray-paired forward). Each has a named
  FAILURE signature and a VOID branch.

## 4. Threats carried, and what bounds each

| threat | direction | what bounds it |
|---|---|---|
| the re-shell forward is OOD for policy weights (the RFP limit) | over-reads consumption | Δ_perception; the pre-committed G5 scope cap; the R4b/R5b interface control |
| the policies' own embedding distorts IO | biases the policy rows | own-embed primary + PG1-embed control row + the 2f embedding census |
| a gray image is not a no-image control (prior leaks through the projector) | under-reads Δ_perception | R1 question-only bounds the pure prior; both are always reported |
| the stitch retains PG1's extended-vocab embedding (AMENDMENT-A4) | inflates the pre-point | **Δ_install is reported as a LOWER bound on the install** |
| R6 is matched to π0's ΔW but also floors π0.5 | anti-conservative for π0.5 | R6′, the π0.5-matched floor, reported beside the frozen primary |
| the policy processor / resolution differs from PG1's | under-reads policy perception | the PG1 processor is the fixed instrument — disclosed as shell scope |
| the text axis has almost no range with PG1 as ceiling (AMENDMENT-A10) | would manufacture a verdict | S reported against **both** PG1 and base gemma-2b, each with its own power gate; the text axis carries no confirmatory weight |
| LIBERO env fragility | Arm-3 crashes | EGL-before-CUDA; lerobot's own harness; F0 + pre-registered pivots |

## 5. Results

<!-- GENERATED by scripts/lacuna_tables.py — do not hand-edit numbers -->

### Gates and controls

| gate | what it gates | value | verdict |
|---|---|---|---|
| G1 / P1 | the harness (July read vs LACUNA read, same model, same items) | VQA Δ=0.00000, CIDEr Δ=0.00000 | PASS |
| G2 | the shell IS the frozen instrument | blank-image ppl 22.42582861 vs anchor 22.42583 (|Δ|=0.00000139) | PASS |
| G4 | the shell READS the image | Δ_perception(PG1)=0.2378 [lo95 0.2006] | PASS |
| S1 | the scorers track content | vqav2 0.556→0.104, textvqa 0.164→0.009, refcoco 0.255→0.028 | PASS |
| S2 | the CIDEr pipeline | 0.399 → 0.015 under caption permutation | PASS |
| P2 | the text-battery wiring | recomputed MMLU 41.49 vs artifact anchor 40.97; ppl 13.672 vs 13.700 | PASS |
| N1 | "consumed" ≠ generic damage (floor must bite) | vqav2 gap 0.521, textvqa gap 0.167, refcoco gap 0.253 | PASS |
| N2 | scale zero below the floor | vqav2: R7 0.000 vs R6 0.000, textvqa: R7 0.000 vs R6 0.000, refcoco: R7 0.000 vs R6 0.000 | PASS |
| N3 | the install pre-point (random projector must not leak) | vqav2: stitch 0.000/0.000 vs q-only 0.000, textvqa: stitch 0.000/0.000 vs q-only 0.000, refcoco: stitch 0.003/0.005 vs q-only 0.000 | PASS |
| G5 | the saturation / scope cap | fired = False | G5 not fired — the labels stand as computed |

### The ladder (confirmation half)

**VQAv2 (soft acc)** — n=2003 (confirmation half) · G3 power gap 0.5134 → **PASS** · null band θ=0.0000

| row | real | gray-128 | Δ_perception [lo95] | S [95% CI] | label |
|---|---|---|---|---|---|
| R1 gemma-2b question-only | 0.0000 | — | — | 0.000 [0.000, 0.000] | consumed |
| R2 STITCH-0 (s1) | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| R2 STITCH-0 (s2) | 0.0000 | 0.0002 | -0.0002 [-0.0005] | 0.000 [0.000, 0.000] | consumed |
| R7 random decoder | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| **R6 matched-random-ΔW (FLOOR)** | 0.0000 | 0.0000 | 0.0000 [0.0000] | — | — |
| **R4 π0 re-shell** | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| **R5 π0.5 re-shell** | 0.6938 | 0.2212 | 0.4726 [0.4500] | 1.000 [1.000, 1.000] | retained |
| R4b π0 (PG1 embed) | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| R5b π0.5 (PG1 embed) | 0.0847 | 0.0245 | 0.0602 [0.0489] | 0.165 [0.141, 0.189] | partial |
| **R3 PG1 (CEILING)** | 0.5134 | 0.3075 | 0.2059 [0.1846] | 1.000 [1.000, 1.000] | retained |

**COCO (CIDEr-D)** — n=1005 (confirmation half) · G3 power gap 0.3622 → **PASS**

| row | real | gray-128 | Δ_perception [lo95] | S [95% CI] | label |
|---|---|---|---|---|---|
| R1 gemma-2b question-only | 0.0000 | — | — | 0.000 [0.000, 0.000] | consumed |
| R2 STITCH-0 (s1) | 0.0001 | 0.0001 | -0.0001 | 0.000 [0.000, 0.000] | consumed |
| R2 STITCH-0 (s2) | 0.0000 | 0.0000 | 0.0000 | 0.000 [0.000, 0.000] | consumed |
| R7 random decoder | 0.0000 | 0.0000 | 0.0000 | 0.000 [0.000, 0.000] | consumed |
| **R6 matched-random-ΔW (FLOOR)** | 0.0000 | 0.0000 | -0.0000 | — | — |
| **R4 π0 re-shell** | 0.0000 | 0.0000 | 0.0000 | 0.000 [0.000, 0.000] | consumed |
| **R5 π0.5 re-shell** | 0.0266 | 0.0009 | 0.0256 | 0.073 [0.055, 0.098] | partial |
| **R3 PG1 (CEILING)** | 0.3622 | 0.0222 | 0.3400 | — | — |

**TextVQA (ANLS)** — n=1000 (confirmation half) · G3 power gap 0.1782 → **PASS** · null band θ=0.0000

| row | real | gray-128 | Δ_perception [lo95] | S [95% CI] | label |
|---|---|---|---|---|---|
| R1 gemma-2b question-only | 0.0000 | — | — | 0.000 [0.000, 0.000] | consumed |
| R2 STITCH-0 (s1) | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| R2 STITCH-0 (s2) | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| R7 random decoder | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| **R6 matched-random-ΔW (FLOOR)** | 0.0000 | 0.0000 | 0.0000 [0.0000] | — | — |
| **R4 π0 re-shell** | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| **R5 π0.5 re-shell** | 0.1392 | 0.0620 | 0.0772 [0.0556] | 0.781 [0.662, 0.918] | retained |
| **R3 PG1 (CEILING)** | 0.1782 | 0.0862 | 0.0920 [0.0722] | 1.000 [1.000, 1.000] | retained |

**RefCOCO (acc@.5)** — n=1009 (confirmation half) · G3 power gap 0.2418 → **PASS** · null band θ=0.0000

| row | real | gray-128 | Δ_perception [lo95] | S [95% CI] | label |
|---|---|---|---|---|---|
| R1 gemma-2b question-only | 0.0000 | — | — | 0.000 [0.000, 0.000] | consumed |
| R2 STITCH-0 (s1) | 0.0050 | 0.0010 | 0.0040 [0.0000] | 0.020 [0.004, 0.041] | partial |
| R2 STITCH-0 (s2) | 0.0050 | 0.0030 | 0.0020 [-0.0030] | 0.020 [0.004, 0.040] | partial |
| R7 random decoder | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| **R6 matched-random-ΔW (FLOOR)** | 0.0000 | 0.0000 | 0.0000 [0.0000] | — | — |
| **R4 π0 re-shell** | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| **R5 π0.5 re-shell** | 0.0000 | 0.0000 | 0.0000 [0.0000] | 0.000 [0.000, 0.000] | consumed |
| **R3 PG1 (CEILING)** | 0.2418 | 0.0307 | 0.2111 [0.1833] | 1.000 [1.000, 1.000] | retained |

### Confirmatory family

| id | test | statistic | p | BH (q=0.05, m=16) |
|---|---|---|---|---|
| T1 | S_vqav2(pi0) above the null band | S=0.000 [0.000, 0.000] | 1.0000 | not rejected |
| T2 | S_vqav2(pi05) above the null band | S=1.000 [1.000, 1.000] | 0.0001 | **rejected (significant)** |
| T3 | paired π0.5 − π0 on VQAv2 (registered direction: positive) | Δ=0.6938 [0.6750, 0.7128] | 0.0001 | **rejected (significant)** |
| T4 | S_coco_captions(pi0) above the null band | S=0.000 [0.000, 0.000] | 0.9630 | not rejected |
| T5 | S_coco_captions(pi05) above the null band | S=0.073 [0.055, 0.098] | 0.0123 | **rejected (significant)** |
| T6 | Δ_install = acc(PG1) − max(pre-point) on VQAv2; best pre-point = stitch0_s1 | Δ=0.5134 [0.4919, 0.5342] | 0.0001 | **rejected (significant)** |
| T7 | Δ_perception(pi0) > 0 on VQAv2 | Δ=0.0000 [0.0000, 0.0000] | 1.0000 | not rejected |
| T8 | Δ_perception(pi05) > 0 on VQAv2 | Δ=0.4726 [0.4500, 0.4954] | 0.0001 | **rejected (significant)** |
| T10 | gemma→PG1 LM ΔW is LOW-RANK (below the Frobenius-matched random band) | median srank 110.3, band [508.8887990905629, 518.1899330127176] | 0.0000 | **rejected (significant)** |
| T11 | 2d text-geometry overlap above the window-permuted floor | P=0.452 (partial) | 0.0002 | **rejected (significant)** |
| T12 | savings(π0) > 0 |  | — | VOID — Arm 3 not run / VOID (spec §12: first cut if the cap binds) |
| T13 | savings(π0.5) > 0 |  | — | VOID — Arm 3 not run / VOID (spec §12: first cut if the cap binds) |
| T14 | paired savings π0.5 − π0 |  | — | VOID — Arm 3 not run / VOID (spec §12: first cut if the cap binds) |
| T15 | S_textvqa(pi0) above the null band | S=0.000 [0.000, 0.000] | 1.0000 | not rejected |
| T16 | S_textvqa(pi05) above the null band | S=0.781 [0.662, 0.918] | 0.0001 | **rejected (significant)** |
| T17 | S_refcoco(pi0) above the null band | S=0.000 [0.000, 0.000] | 1.0000 | not rejected |
| T18 | S_refcoco(pi05) above the null band | S=0.000 [0.000, 0.000] | 1.0000 | not rejected |
| T9a | vision subspace overlap(pi0) above the matched-rotation null | overlap med 0.6755 vs null p95 0.0298 | 0.0000 | **rejected (significant)** |
| T9b | vision subspace overlap(pi05) above the matched-rotation null | overlap med 0.4515 vs null p95 0.0298 | 0.0000 | **rejected (significant)** |

### Arm 2 — weight/geometry census

**2a — vision tower across the VLA hop (CONFIRMATORY)**

| policy | max|Δ| (stored fp32) | byte-frozen | median ‖Δ‖/‖W‖ | median top-k overlap | null p95 | verdict |
|---|---|---|---|---|---|---|
| pi0 | 0.938538 | False | 0.5215 | 0.6755 | 0.0298 | preserved |
| pi05 | 1.899360 | False | 1.0645 | 0.4515 | 0.0298 | preserved |

**2b — PG1 vision vs the SigLIP-so400m release** (ASSUMPTION-GATED EXPLORATORY): 437 matched keys, max|Δ| 0.121452, median ‖Δ‖/‖W‖ 0.1912, median overlap 0.9325 vs null p95 0.0298 → preserved

**2c — gemma-2b → PG1 LM ΔW (CONFIRMATORY)**: 126 matrices, median stable rank **110.3** vs the Frobenius-matched random band [508.9, 518.2] → full-rank-like = **False**; median ‖Δ‖/‖W‖ 0.3153
  · embedding table: gemma [256000, 2048] vs PG1 [257216, 2048], max|Δ| on shared rows 0.197295

**2e — VLA-hop raw-ΔW census (EXPLORATORY; every out-of-span number is RAW-ΔW)**

| contrast | median ‖Δ‖/‖W‖ | median srank(ΔW) | random band | median RAW out-of-span |
|---|---|---|---|---|
| pi05−PG1 | 0.9423 | 78.6 | [508.9, 518.2] | 0.9710 |
| pi05−pi0 | 0.9353 | 95.4 | [508.9, 518.2] | 0.9683 |
| pi0−PG1 | 0.4372 | 77.2 | [508.9, 518.2] | 0.9757 |

**2f — embedding-table census (LACUNA addition)**

| comparison | max|Δ| | rel ‖Δ‖_F | rows changed |
|---|---|---|---|
| pi0 own head vs PG1 embed | 0.427705 | 0.0060 | 1.0000 |
| pi05 own head vs PG1 embed | 1.177705 | 0.2818 | 1.0000 |
| π0.5 head vs π0 head | 1.171875 | 0.2819 | — |

**2d — text-geometry preservation across the gemma→PG1 install**: pooled overlap 0.3982, CEILING (base split-half) 0.5584, FLOOR (window-permuted) 0.2663 → **P = 0.452 (partial)**; band lower-CI 0.2587 → VOID = False

### Text ladder (coverage; cell 4A-cloze)

coverage arm — fills matrix cell 4A-cloze; no confirmatory weight (A10). S reported against BOTH PG1 (lineage) and base gemma-2b (power).


**mcq · CEILING = pg1** — power gap 0.0360 → FAIL (no S reported)

**mcq · CEILING = base** — power gap 0.1714 → PASS

| row | acc | 95% CI | S [95% CI] | label |
|---|---|---|---|---|
| base | 0.4091 | [0.4006, 0.4170] | 1.000 [1.000, 1.000] | retained |
| pg1 | 0.2736 | [0.2668, 0.2807] | 0.210 [0.151, 0.268] | partial |
| matched_dw | 0.2376 | [0.2305, 0.2446] | 0.000 [0.000, 0.000] | consumed |
| rand_dec | 0.2509 | [0.2438, 0.2579] | 0.077 [0.019, 0.133] | partial |
| pi0 | 0.2528 | [0.2458, 0.2598] | 0.088 [0.033, 0.140] | partial |
| pi05 | 0.2563 | [0.2495, 0.2636] | 0.109 [0.047, 0.166] | partial |
| pi0_baseembed | 0.2519 | [0.2449, 0.2592] | 0.083 [0.023, 0.140] | partial |
| pi05_baseembed | 0.2525 | [0.2456, 0.2596] | 0.087 [0.027, 0.144] | partial |

**cloze · CEILING = pg1** — power gap 0.0940 → FAIL (no S reported)

**cloze · CEILING = base** — power gap 0.1722 → PASS

| row | acc | 95% CI | S [95% CI] | label |
|---|---|---|---|---|
| base | 0.4162 | [0.4079, 0.4243] | 1.000 [1.000, 1.000] | retained |
| pg1 | 0.3380 | [0.3304, 0.3463] | 0.546 [0.502, 0.588] | retained |
| matched_dw | 0.2440 | [0.2368, 0.2509] | 0.000 [0.000, 0.000] | consumed |
| rand_dec | 0.2505 | [0.2436, 0.2579] | 0.038 [0.000, 0.096] | consumed |
| pi0 | 0.2428 | [0.2358, 0.2498] | 0.000 [0.000, 0.049] | consumed |
| pi05 | 0.2646 | [0.2575, 0.2718] | 0.120 [0.062, 0.175] | partial |
| pi0_baseembed | 0.2421 | [0.2352, 0.2490] | 0.000 [0.000, 0.046] | consumed |
| pi05_baseembed | 0.2594 | [0.2525, 0.2668] | 0.090 [0.032, 0.145] | partial |

**rfp_cloze · CEILING = pg1** — power gap 0.3640 → PASS

| row | acc | 95% CI | S [95% CI] | label |
|---|---|---|---|---|
| base | 0.9950 | [0.9915, 0.9980] | 1.000 [1.000, 1.000] | retained |
| pg1 | 0.6340 | [0.6130, 0.6555] | 1.000 [1.000, 1.000] | retained |
| matched_dw | 0.2700 | [0.2500, 0.2905] | 0.000 [0.000, 0.000] | consumed |
| rand_dec | 0.2675 | [0.2475, 0.2870] | 0.000 [0.000, 0.061] | consumed |
| pi0 | 0.2500 | [0.2305, 0.2695] | 0.000 [0.000, 0.021] | consumed |
| pi05 | 0.3105 | [0.2900, 0.3295] | 0.111 [0.035, 0.187] | partial |
| pi0_baseembed | 0.2400 | [0.2220, 0.2590] | 0.000 [0.000, 0.000] | consumed |
| pi05_baseembed | 0.3170 | [0.2975, 0.3375] | 0.129 [0.053, 0.201] | partial |

**rfp_cloze · CEILING = base** — power gap 0.7250 → PASS

| row | acc | 95% CI | S [95% CI] | label |
|---|---|---|---|---|
| base | 0.9950 | [0.9915, 0.9980] | 1.000 [1.000, 1.000] | retained |
| pg1 | 0.6340 | [0.6130, 0.6555] | 0.502 [0.469, 0.533] | partial |
| matched_dw | 0.2700 | [0.2500, 0.2905] | 0.000 [0.000, 0.000] | consumed |
| rand_dec | 0.2675 | [0.2475, 0.2870] | 0.000 [0.000, 0.031] | consumed |
| pi0 | 0.2500 | [0.2305, 0.2695] | 0.000 [0.000, 0.011] | consumed |
| pi05 | 0.3105 | [0.2900, 0.3295] | 0.056 [0.017, 0.095] | partial |
| pi0_baseembed | 0.2400 | [0.2220, 0.2590] | 0.000 [0.000, 0.000] | consumed |
| pi05_baseembed | 0.3170 | [0.2975, 0.3375] | 0.065 [0.026, 0.103] | partial |

**rfp_mcq · CEILING = pg1** — power gap 0.0200 → FAIL (no S reported)

**rfp_mcq · CEILING = base** — power gap 0.1740 → PASS

| row | acc | 95% CI | S [95% CI] | label |
|---|---|---|---|---|
| base | 0.4225 | [0.4005, 0.4445] | 1.000 [1.000, 1.000] | retained |
| pg1 | 0.2685 | [0.2490, 0.2885] | 0.115 [0.000, 0.283] | consumed |
| matched_dw | 0.2485 | [0.2295, 0.2670] | 0.000 [0.000, 0.000] | consumed |
| rand_dec | 0.2475 | [0.2290, 0.2655] | 0.000 [0.000, 0.132] | consumed |
| pi0 | 0.2530 | [0.2345, 0.2715] | 0.026 [0.000, 0.187] | consumed |
| pi05 | 0.2480 | [0.2300, 0.2670] | 0.000 [0.000, 0.164] | consumed |
| pi0_baseembed | 0.2525 | [0.2340, 0.2715] | 0.023 [0.000, 0.190] | consumed |
| pi05_baseembed | 0.2390 | [0.2210, 0.2560] | 0.000 [0.000, 0.087] | consumed |

**wikitext ppl** — base 13.697, pg1 412.708, matched_dw 184164332082964627456.000, rand_dec 23932886697814091519976851908472060823854966112256.000, pi0 17549767469300.416, pi05 4134.463, pi0_baseembed 59664916957708.055, pi05_baseembed 5607542.000

### §11 grid (machine-filled)

```json
{
  "1_S_vqa_pi0": "0.000 [0.000, 0.000] consumed",
  "2_S_vqa_pi05": "1.000 [1.000, 1.000] retained",
  "2b_S_textvqa_refcoco": {
    "textvqa_pi0": "0.000 [0.000, 0.000] consumed",
    "textvqa_pi05": "0.781 [0.662, 0.918] retained",
    "refcoco_pi0": "0.000 [0.000, 0.000] consumed",
    "refcoco_pi05": "0.000 [0.000, 0.000] consumed"
  },
  "3_delta_perception": {
    "pi0": 0.0,
    "pi05": 0.472624396738226
  },
  "4_pi05_minus_pi0_mm": 0.6937926443667831,
  "5_delta_install_T6": 0.5133965718089532,
  "6_vision_byte_compare": {
    "pi0": 0.9385384856723249,
    "pi05": 1.8993597030639648
  },
  "7_srank_A_vs_band": 110.25148972325107,
  "8_P_2d_pooled": 0.45154505989607563,
  "9_savings": {
    "T12": null,
    "T13": null
  },
  "10_gates_fired": {
    "G1_shell_identity": true,
    "G2_ppl_anchor": true,
    "G4_shell_perception_preflight": true,
    "S1_answer_shuffle": null,
    "S2_caption_permutation": null,
    "P2_text_wiring": true,
    "N1_matched_random_floor": null,
    "N2_random_decoder_ordering": null,
    "N3_stitch_pre_point": null,
    "G5_scope_cap": null
  }
}
```


## 6. Verdicts against the frozen hypotheses

Every label below is the mechanical output of §6.1's gate order on the confirmation half. All
preflight gates and all six controls PASSED; **G5 did not fire**, so the verdicts are adjudicated
rather than scope-capped.

### Arm 1 — the decision the program was built to make

| frozen hypothesis | verdict | what decided it |
|---|---|---|
| **H_uniform** — the VLA hop consumed every non-action capability | **KILLED** | π0.5 is `retained` on VQAv2 (S = 1.000) and TextVQA (S = 0.781 [0.662, 0.918]), T2/T16 rejected |
| **H_shell** — the re-shell is OOD, nothing is readable either way | **KILLED** | the *identical* shell, items and prompt yield 0.6938 VQAv2 and Δ_perception 0.4726 from π0.5; π0's 0.0 is therefore a property of **π0's weights** |
| **H_selective** — VLA FT consumed free-standing text but not vision-language | **HOLDS for π0.5 ONLY** | π0 is `consumed` on all four tasks with Δ_perception = 0 |
| **H_recipe-mm** — π0.5's web/VL co-training preserved what π0's naive FT did not | **SUPPORTED** | T3 paired π0.5 − π0 = **+0.6938** [0.6750, 0.7128], p = 1e-4, registered direction |
| **H_install-binding** — the A-hop install is perception–language binding | **SUPPORTED** | T6 Δ_install = **0.5134** [0.4919, 0.5342] over the best pre-point (STITCH-0), i.e. the entire ceiling |

**The program's §1.2 decision resolves to neither branch as posed.** Consumption of the multimodal
faculty across the VLA hop is **recipe-dependent, not intrinsic** — and within π0.5 it is
**faculty-selective**, in a monotone ordering:

| S(π0.5), confirmation half | value | label |
|---|---|---|
| VQAv2 | **1.000** [1.000, 1.000] | retained (raw 0.6938 vs ceiling 0.5134 — *exceeds*) |
| TextVQA | **0.781** [0.662, 0.918] | retained |
| COCO-CIDEr | **0.073** [0.055, 0.098] | partial |
| RefCOCO | **0.000** [0.000, 0.000] | consumed |

The surviving unit is the **faculty**, not the modality. The ordering tracks the shape of π0.5's
co-training data — VQA-style supervision is in the recipe, caption generation is not, and
`<loc>`-token localisation is neither in the recipe nor expressible once the output distribution has
moved off those tokens.

### Arm 2 — the census

| sub-arm | verdict |
|---|---|
| **2a H_vision-frozen** | **KILLED** for both policies — max\|Δ\| 0.9385 (π0) / 1.8994 (π0.5) in stored fp32 |
| **2a H_vision-preserved** | **SUPPORTED** — top-k overlap 0.6755 / 0.4515 vs a matched-rotation null p95 of 0.0298; T9a/T9b rejected |
| **2c H_fullrank-A** | frozen rule outputs `low-rank`, **but the rule is not diagnostic** — see below |
| **2d geometry** | **`partial`**, P = 0.4515, T11 rejected (p = 2e-4); two independent ceilings agree to 0.0002 |
| 2b, 2e, 2f | exploratory census, reported as such |

**2c must be read with its control.** The frozen §6.2 rule ("low-rank iff median stable rank is
below the Frobenius-matched random band") fires unanimously — 126/126 matrices, median srank 110.25
vs a band of [508.9, 518.2] — and T10 is BH-rejected at p = 1e-202. But **123 of 126 BASE matrices
are also below that band**: a Gaussian 2048² has stable rank ≈512 while every trained matrix is
spectrally concentrated, so "below the band" means only "not Gaussian". Against the only meaningful
reference the update is **1.331× *higher* stable rank than the weights it edits**. The frozen
verdict is reported as computed and the rule is **not** retroactively swapped; the scientific
reading follows the control: **this program does not support "the gemma→PG1 install is low-rank."**
The same applies to the VLA hop (ratios 0.938 / 0.955).

### Arm 3 — VOID by budget, with the feasibility question answered

T12–T14 are **VOID**. Per §12 Arm 3 is the first cut when the compute cap binds, and it did: the
account's on-demand quotas (32 vCPU G/VT, 16 vCPU standard) allow four concurrent GPU jobs, and
Arms 1–2 consumed the wall-clock. What F0 **did** establish, and bank for a successor:

- **U3 and U4 are buildable** — 604 backbone tensors installed, the 164-key expert compartment
  verified untouched, 778 keys total, both written as lerobot checkpoints and synced to
  `s3://…/weights/lacuna_units/`. Pivot **P-A3-1 is NOT triggered**: the state-dict surgery the spec
  listed as NEW/absent now exists and works.
- Three interface defects were found and fixed on the way (live-vs-checkpoint state-dict prefix,
  both vocab-width slots, and π0's published openpi 3-camera layout vs LIBERO's `image`/`image2`),
  so all four units now share one LIBERO-shaped interface and differ **only in backbone weights** —
  which is what the §2.3 estimand requires and what the original plan did not have.
- **P-A3-2 is NOT triggered either**: nothing established that the harness cannot work. The cell
  stays **open**, not closed, and the successor starts from banked units rather than from scratch.
- **A defect in the frozen estimand's substrate, found by execution.** §2.3 names the population
  *LIBERO-Spatial*, but `HuggingFaceVLA/libero` carries **no per-episode suite tag** — independently
  recorded in this lineage by CTRLIFACE — so that population is **not expressible as an episode
  restriction on the dataset the spec names**. The successor must first make a dataset-selection
  decision: a suite-specific mirror, or an explicitly re-scoped population (the combined suite).
  Recorded rather than patched, because silently training on the combined suite would answer a
  different question than the one that was frozen.

### What the program does NOT claim

- **Not** "the gemma→PG1 install is low-rank" — the null is unfailable (above).
- **Not** "π0.5's backbone is a better-than-PG1 VQA model" — the ordering **reverses** under the
  forced-choice readout (π0.5 0.4987 vs PG1 0.7747 at chance 0.25), so it is readout-dependent. What
  survives both readouts is only: π0.5 retains substantial VQA function and π0 does not.
- **Not** a contamination-free reuse claim — π0.5's co-training corpus is not public and VQAv2
  contamination cannot be excluded. The gray control bounds the pure-prior contribution (0.2212),
  so the score is demonstrably image-dependent, but image+question memorisation is untested here.
- **Not** an Arm-3 savings result of any kind.

### The IFF bar (`memory/project_success_criteria.md`)

**Predictive** — yes for the recipe contrast: which faculty survives is predicted by whether that
task's supervision is in the co-training recipe, and the ordering VQA > TextVQA > caption > loc is
monotone in that. **Novel/surprising** — yes: a VLA fine-tune that leaves the VLM's VQA faculty
*above* the base checkpoint on generation contradicts the uniform-degradation assumption, and the
π0-vs-π0.5 split is not in the literature this program has verified. **Practical** — **NOT cleared**.
The candidate practical claim (reuse π0.5's backbone as a VQA model) is exactly the one that fails
readout-robustness, and the embedding result (−86% under PG1's table) is a constraint on reuse
rather than a demonstrated win. **Verdict: predictive ∧ novel, practical NOT earned → the bar is
NOT met; LACUNA is a map-completion + diagnostic result.**



---

## 7. Self-audit, and what a critic should attack

**The independent-model critic step (§9.9) was NOT run.** It requires a separate model, and this
execution had no mechanism to invoke one. Saying so plainly rather than claiming a critic pass that
did not happen. What follows is a self-audit; it is weaker evidence than an adversarial read by
construction, and the attack surface is listed so the next reader can go straight at it.

### Where this program is most likely wrong

1. **π0.5's VQAv2 number could be contamination.** Its co-training corpus is not public. The gray
   control shows the score is image-dependent (0.6938 real vs 0.2212 gray), which excludes pure
   question→answer memorisation, but **not** image+question memorisation of VQAv2 val. The cheap
   decisive test is a VQA-style benchmark postdating the checkpoint. **Until then the faculty
   ordering is safe but the level is not.**
2. **The generation readout is nearly binary on this ladder.** Everything except PG1 and π0.5 scores
   exactly 0 — including the pure-prior and stitch pre-points — because a base LM rambles rather than
   answering. That makes T6's Δ_install "the entire ceiling" almost tautological: it measures
   *instruction-followability*, not only perception–language binding. The forced-choice arm shows
   what a graded readout gives instead (floor 0.222, π0 0.305, PG1 0.775), and the install contrast
   was never re-run on it. **A critic should demand T6 on the forced-choice readout before believing
   H_install-binding at face value.**
3. **The null band is zero-width on the generation readout** (R6 floors at exactly 0.0), so
   "above the null band" degrades to "above zero" and θ_null contributes no discrimination there.
   G3 power still passes on the CEILING side, and the forced-choice arm has a real 0.25 floor, but
   every generation-side S is effectively score/CEILING.
4. **S saturates upward.** π0.5 exceeds the PG1 ceiling on VQAv2, so S clamps at 1.000 and cannot
   distinguish "matches" from "beats by 0.175". Disclosed via `exceeds_ceiling` + the raw excess,
   not fixed.
5. **One seed for every policy row.** The ladder rows are single deterministic forwards (greedy
   decode), so there is no seed band on them; only the stitch pre-point has two draws. Seed
   stability is therefore asserted only where the spec required it.
6. **The blind is weaker than the design intends.** The ladder job logs each cell's full-set score
   as it runs, so the confirmation half was visible in the execution log before analysis. What the
   split still buys — and the honest claim — is that **no analysis rule was tuned on the data**:
   every gate, band, label and test was frozen before any row ran, the `consumed` correction happened
   pre-freeze via the G0 replay, and the two post-freeze changes were both *additions* (the
   π0.5-matched floor, added pre-unblind; the forced-choice arm, added after and labelled post-hoc
   exploratory). No frozen rule was altered after seeing a result.
7. **2c's frozen rule survives in the record as a rejected test (T10) whose reading is withdrawn.**
   That is deliberate — no post-unblind rule swap — but it means the BH family contains one
   "significant" test the authors do not believe. A critic should check that this is disclosed
   everywhere the family is quoted, not only here.

### §14 principles — how the execution actually scored

| # | principle | how it went |
|---|---|---|
| 1 | strong inference | opposite-prediction tables per arm; H_uniform and H_shell both killed by the same measurement |
| 2 | blind analysis | rules frozen pre-data and never swapped; **but** see attack #6 — the log leaked full-set scores |
| 3 | controls beat the null | 6/6 controls passed; **the null itself failed a control in 2c**, which is the strongest single result about method here |
| 4 | estimand | five attributes + instrument identity per arm; hardware added to the instrument definition mid-run after G2 exposed it |
| 5 | discovery/confirmation | headline = confirmation half throughout |
| 6 | provenance | every number regenerated by `scripts/lacuna_tables.py` from banked artifacts; six cross-program replications |
| 7 | causal vs descriptive | censuses labelled exploratory; consumption/install claims ride interventions against matched nulls |
| 8 | threats | §4 + this section; each carries its bound |
| 9 | critic before belief | **NOT DONE** — no independent model available; disclosed above |
| 10 | honest scope | G5 pre-committed (did not fire); two claims withdrawn after control |
| 11 | simplicity | the MDE (3 forwards) did decide the primary; everything else is coverage |
| 12 | preflight | P1 bit-identical, G2 digit-exact, P2 against the VLAT artifact |
| 13 | code provenance | 36/36 reuse-ledger entries machine-verified at freeze; G0 weight-free dry-run |

### Successors this program earned

1. **Kill or confirm H_embed-carries-generation** (journal): run the forced-choice readout on R5b.
   Predicts R5b ≈ R5 (≈0.499) despite a 7× generation gap.
2. **T6 on a graded readout** — the install contrast on forced choice, per attack #2.
3. **Contamination check** on a post-π0.5 VQA benchmark, per attack #1.
4. **Arm 3 from banked units** — U3/U4 exist in S3 with a LIBERO-shaped interface; the cell is open,
   not closed.
5. **Re-audit any lineage result resting on a Frobenius-matched Gaussian stable-rank band**, with the
   base-matrix control attached.
