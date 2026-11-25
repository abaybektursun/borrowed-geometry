# SINKPATCH — results (2026-09-07T04:49:44Z)

Spec `studies/sinkpatch/SPEC.md @ sinkpatch-freeze-1`; cells: H5p `studies/sinkpatch/results/w7/sink-H5p/1/out`, H5 `studies/sinkpatch/results/w7/sink-H5/1/out`, H4 `studies/sinkpatch/results/w7/sink-H4/1/out`.
Bootstrap 2000 paired draws, seed 1337. R = recovered share of the parent–child margin (1 = the parent, 0 = the child). Numbers below are copied from `verdict.json`.

## Results

1. **H5′ (MolmoAct2 → MolmoAct2-DROID), B3 (wikitext mean NLL, 54 scored windows).** The child loses 0.395 nats [0.378, 0.414]. The sink patch recovers R -0.00 [-0.01, -0.00]; the random-position patch +0.00 [-0.00, +0.00]; the first-content-token patch -0.01 [-0.01, -0.00]; the all-position patch +0.43 [+0.41, +0.45]; calibration (calib_bias) +0.38 [+0.36, +0.40]. Label: H_sink REFUTED.
2. **H5 (MolmoAct2 → MolmoAct2-LIBERO), B3 (wikitext mean NLL, 54 scored windows).** The child loses 0.287 nats [0.278, 0.296]. The sink patch recovers R -0.00 [-0.00, +0.00]; the random-position patch +0.00 [+0.00, +0.00]; the first-content-token patch -0.01 [-0.01, -0.01]; the all-position patch +0.63 [+0.61, +0.65]; calibration (calib_bias) -0.01 [-0.02, +0.00]. Label: H_sink REFUTED.
3. **H4 (MolmoAct2-Pretrain → MolmoAct2), B3 (wikitext mean NLL, 54 scored windows).** The child loses 0.125 nats [0.118, 0.132]. The sink patch recovers R -0.00 [-0.00, +0.00]; the random-position patch +0.00 [-0.00, +0.00]; the first-content-token patch -0.00 [-0.01, +0.00]; the all-position patch +0.23 [+0.19, +0.26]; calibration (calib_bias_temp) +0.24 [+0.22, +0.26]. Label: H_sink REFUTED.
4. **P1 (held out): R(bos_parent) at H5′ vs H5.** moot (both hops REFUTED) — R -0.00 vs -0.00; difference interval [-0.01, -0.00] (below).
5. **P2 (held out): start-token state relative shift, band median.** CONFIRMED — H4 0.034, H5 0.054, H5p 0.113.
6. **P3 (disclosed): first-content-token mean-state relative shift from the banks.** REFUTED — H4 1.555, H5 0.244, H5p 0.966.
7. **P4:** CONFIRMED — R(bos_parent) at H4 -0.00 (upper CI +0.00).
8. **P5:** CONFIRMED — H5p: G1 True, R(bos_random) -3.13; H5: G1 True, R(bos_random) -5.15; H4: G1 True, R(bos_random) -7.59.

## H5′ (MolmoAct2 → MolmoAct2-DROID)

**Gates.**
- G0 known number: clean strict discovery 13/63 vs W1 13 → pass; per-item disagreements 0
- G1 identity: B1 top-1 agreement 1.000, B3 mean |ΔNLL| 0.00000 nats → pass
- G2 loss present: B3 +0.395 [+0.378, +0.414] nats; B1 +0.137 [+0.041, +0.233] → pass
- G3 prompt-independence of the position-0 state: max band relative difference 7.48e-05 → pass; `bos_parent` vs `bos_parent_unrelated` top-1 agreement 1.0
- G4 ceiling: R_B3(all_parent) +0.43 [lo +0.41] → FAIL (magnitude clauses VOID)
- G5 samples opened and journaled: True

**Decision (§6, B3 primary).**
- **H_sink: REFUTED.** R(bos_parent) -0.00 [-0.01, -0.00]; minus posrand_parent -0.00 [-0.01, -0.00]; minus calib_bias -0.38 [-0.40, -0.36].
- **H_pos1: REFUTED.** R(pos1_parent) -0.01 [-0.01, -0.00]; minus posrand_parent -0.01 [-0.01, -0.00].
- **H_prior: UNDECIDED.** R(calib_bias) +0.38; patch arms beating calibration by ≥ 0.25: none.
- **H_content:** not the label (every single-position arm's upper CI below 0.25: True; R(all_parent) +0.43).
- B1 (secondary, 73 confirmation strict items; one item = 0.10 of R): H_sink REFUTED, H_pos1 REFUTED, H_prior SUPPORTED.

**Arms.**

| arm | what | B3 mean NLL (nats) | R_B3 [95 % CI] | B1 strict acc | R_B1 [95 % CI] | B1 entropy (nats) |
|---|---|---|---|---|---|---|
| `parent` | the parent as run | 2.715 | — | 0.315 | — | 2.55 |
| `clean` | the child as run | 3.110 | — | 0.178 | — | 5.48 |
| `bos_self` | identity (child's own position-0 state) | 3.110 | +0.00 [+0.00, +0.00] | 0.178 | +0.00 [+0.00, +0.00] | 5.48 |
| `bos_parent` | **sink patch**: parent's position-0 state, band layers | 3.112 | -0.00 [-0.01, -0.00] | 0.192 | +0.10 [+0.00, +0.40] | 5.51 |
| `bos_parent_unrelated` | same, state captured on the unrelated text | 3.112 | -0.01 [-0.01, -0.00] | 0.192 | +0.10 [+0.00, +0.40] | 5.51 |
| `bos_rescaled` | child's position-0 state at the parent's norm | 3.109 | +0.00 [+0.00, +0.00] | 0.192 | +0.10 [+0.00, +0.40] | 5.47 |
| `bos_random` | random vector at the parent's norm (destructive null) | 4.348 | -3.13 [-3.81, -2.47] | 0.014 | -1.20 [-4.50, -0.44] | 7.35 |
| `pos1_parent` | parent's state at position 1 (first content token) | 3.112 | -0.01 [-0.01, -0.00] | 0.178 | +0.00 [+0.00, +0.00] | 5.49 |
| `posrand_parent` | **structured null**: parent's state at one random content position | 3.110 | +0.00 [-0.00, +0.00] | 0.219 | +0.30 [+0.00, +0.84] | 5.35 |
| `bos_pos1_parent` | positions 0 and 1 | 3.114 | -0.01 [-0.01, -0.01] | 0.178 | +0.00 [-0.43, +0.33] | 5.51 |
| `all_parent` | **ceiling**: every position, band layers | 2.940 | +0.43 [+0.41, +0.45] | 0.219 | +0.30 [-0.17, +0.73] | 4.72 |
| `bos_parent_alllayers` | position 0 at all 36 layers | 3.110 | -0.00 [-0.01, +0.01] | 0.178 | +0.00 [-0.43, +0.33] | 5.48 |
| `calib_bias` | child logits + oracle bias (fit set) | 2.961 | +0.38 [+0.36, +0.40] | 0.247 | +0.50 [+0.00, +1.25] | 3.86 |
| `calib_bias_temp` | bias + temperature | 2.961 | +0.38 [+0.36, +0.40] | 0.247 | +0.50 [+0.00, +1.25] | 3.86 |

**Start-token state.** Parent norm (band median) 10858, child 12078; relative shift band median 0.113; norm ratio 1.11; cosine at layers 12/20/31: 1.000 / 1.000 / 1.000.
**First content token on the B1 prompts (layer 12).** Mean norm parent 158 → child 134; massive fraction 0.01 → 0.01.
**Calibration.** B3 bias norm 775.3, T 1.0; B1 bias norm 591.0, T 1.0.

## H5 (MolmoAct2 → MolmoAct2-LIBERO)

**Gates.**
- G0 known number: clean strict discovery 14/63 vs W1 14 → pass; per-item disagreements 0
- G1 identity: B1 top-1 agreement 1.000, B3 mean |ΔNLL| 0.00000 nats → pass
- G2 loss present: B3 +0.287 [+0.278, +0.296] nats; B1 +0.110 [+0.027, +0.205] → pass
- G3 prompt-independence of the position-0 state: max band relative difference 1.18e-02 → FAIL; `bos_parent` vs `bos_parent_unrelated` top-1 agreement 1.0
- G4 ceiling: R_B3(all_parent) +0.63 [lo +0.61] → pass
- G5 samples opened and journaled: True

**Decision (§6, B3 primary).**
- **H_sink: REFUTED.** R(bos_parent_unrelated) -0.00 [-0.00, +0.00]; minus posrand_parent -0.00 [-0.00, -0.00]; minus calib_bias +0.01 [-0.01, +0.02]. (read from `bos_parent_unrelated` because G3 (prompt-independence) failed; the `bos_parent` reading is beside it; bos_parent itself: REFUTED, R -0.00 [-0.00, +0.00])
- **H_pos1: REFUTED.** R(pos1_parent) -0.01 [-0.01, -0.01]; minus posrand_parent -0.01 [-0.02, -0.01].
- **H_prior: REFUTED.** R(calib_bias) -0.01; patch arms beating calibration by ≥ 0.25: ['all_parent'].
- **H_content:** SUPPORTED (every single-position arm's upper CI below 0.25: True; R(all_parent) +0.63).
- B1 (secondary, 73 confirmation strict items; one item = 0.12 of R): H_sink REFUTED, H_pos1 UNDECIDED, H_prior UNDECIDED.

**Arms.**

| arm | what | B3 mean NLL (nats) | R_B3 [95 % CI] | B1 strict acc | R_B1 [95 % CI] | B1 entropy (nats) |
|---|---|---|---|---|---|---|
| `parent` | the parent as run | 2.715 | — | 0.315 | — | 2.55 |
| `clean` | the child as run | 3.002 | — | 0.205 | — | 3.27 |
| `bos_self` | identity (child's own position-0 state) | 3.002 | +0.00 [+0.00, +0.00] | 0.205 | +0.00 [+0.00, +0.00] | 3.27 |
| `bos_parent` | **sink patch**: parent's position-0 state, band layers | 3.002 | -0.00 [-0.00, +0.00] | 0.205 | +0.00 [+0.00, +0.00] | 3.27 |
| `bos_parent_unrelated` | same, state captured on the unrelated text | 3.002 | -0.00 [-0.00, +0.00] | 0.205 | +0.00 [+0.00, +0.00] | 3.27 |
| `bos_rescaled` | child's position-0 state at the parent's norm | 3.003 | -0.00 [-0.00, -0.00] | 0.205 | +0.00 [+0.00, +0.00] | 3.27 |
| `bos_random` | random vector at the parent's norm (destructive null) | 4.480 | -5.15 [-6.01, -4.27] | 0.014 | -1.75 [-7.45, -0.60] | 6.28 |
| `pos1_parent` | parent's state at position 1 (first content token) | 3.005 | -0.01 [-0.01, -0.01] | 0.219 | +0.12 [+0.00, +0.67] | 3.26 |
| `posrand_parent` | **structured null**: parent's state at one random content position | 3.002 | +0.00 [+0.00, +0.00] | 0.219 | +0.12 [+0.00, +0.80] | 3.26 |
| `bos_pos1_parent` | positions 0 and 1 | 3.005 | -0.01 [-0.02, -0.01] | 0.219 | +0.12 [+0.00, +0.67] | 3.27 |
| `all_parent` | **ceiling**: every position, band layers | 2.821 | +0.63 [+0.61, +0.65] | 0.274 | +0.62 [-0.16, +1.70] | 2.89 |
| `bos_parent_alllayers` | position 0 at all 36 layers | 2.999 | +0.01 [+0.01, +0.02] | 0.192 | -0.12 [-0.72, +0.00] | 3.27 |
| `calib_bias` | child logits + oracle bias (fit set) | 3.004 | -0.01 [-0.02, +0.00] | 0.205 | +0.00 [-0.70, +0.75] | 3.50 |
| `calib_bias_temp` | bias + temperature | 3.004 | -0.01 [-0.02, +0.00] | 0.205 | +0.00 [-0.70, +0.75] | 3.84 |

**Start-token state.** Parent norm (band median) 10858, child 11439; relative shift band median 0.054; norm ratio 1.05; cosine at layers 12/20/31: 1.000 / 1.000 / 1.000.
**First content token on the B1 prompts (layer 12).** Mean norm parent 158 → child 502; massive fraction 0.01 → 0.05.
**Calibration.** B3 bias norm 900.4, T 1.0; B1 bias norm 999.4, T 1.05.

## H4 (MolmoAct2-Pretrain → MolmoAct2)

**Gates.**
- G0 known number: clean strict discovery 23/63 vs W1 23 → pass; per-item disagreements 0
- G1 identity: B1 top-1 agreement 1.000, B3 mean |ΔNLL| 0.00000 nats → pass
- G2 loss present: B3 +0.125 [+0.118, +0.132] nats; B1 +0.055 [+0.000, +0.123] → pass
- G3 prompt-independence of the position-0 state: max band relative difference 8.09e-05 → pass; `bos_parent` vs `bos_parent_unrelated` top-1 agreement 0.996078431372549
- G4 ceiling: R_B3(all_parent) +0.23 [lo +0.19] → FAIL (magnitude clauses VOID)
- G5 samples opened and journaled: True

**Decision (§6, B3 primary).**
- **H_sink: REFUTED.** R(bos_parent) -0.00 [-0.00, +0.00]; minus posrand_parent -0.00 [-0.00, +0.00]; minus calib_bias_temp -0.24 [-0.26, -0.22].
- **H_pos1: UNDECIDED.** R(pos1_parent) -0.00 [-0.01, +0.00]; minus posrand_parent -0.00 [-0.01, +0.00].
- **H_prior: UNDECIDED.** R(calib_bias_temp) +0.24; patch arms beating calibration by ≥ 0.25: none.
- **H_content:** not the label (every single-position arm's upper CI below 0.25: True; R(all_parent) +0.23).
- B1 (secondary, 73 confirmation strict items; one item = 0.25 of R): H_sink N/A (no lost margin), H_pos1 N/A (no lost margin), H_prior UNDECIDED.

**Arms.**

| arm | what | B3 mean NLL (nats) | R_B3 [95 % CI] | B1 strict acc | R_B1 [95 % CI] | B1 entropy (nats) |
|---|---|---|---|---|---|---|
| `parent` | the parent as run | 2.590 | — | 0.370 | — | 2.32 |
| `clean` | the child as run | 2.715 | — | 0.315 | — | 2.55 |
| `bos_self` | identity (child's own position-0 state) | 2.715 | +0.00 [+0.00, +0.00] | 0.315 | N/A | 2.55 |
| `bos_parent` | **sink patch**: parent's position-0 state, band layers | 2.715 | -0.00 [-0.00, +0.00] | 0.301 | N/A | 2.54 |
| `bos_parent_unrelated` | same, state captured on the unrelated text | 2.715 | -0.00 [-0.00, +0.00] | 0.301 | N/A | 2.54 |
| `bos_rescaled` | child's position-0 state at the parent's norm | 2.715 | -0.00 [-0.00, -0.00] | 0.301 | N/A | 2.55 |
| `bos_random` | random vector at the parent's norm (destructive null) | 3.665 | -7.59 [-9.05, -6.24] | 0.014 | N/A | 4.62 |
| `pos1_parent` | parent's state at position 1 (first content token) | 2.715 | -0.00 [-0.01, +0.00] | 0.301 | N/A | 2.55 |
| `posrand_parent` | **structured null**: parent's state at one random content position | 2.715 | +0.00 [-0.00, +0.00] | 0.315 | N/A | 2.47 |
| `bos_pos1_parent` | positions 0 and 1 | 2.715 | -0.00 [-0.01, +0.00] | 0.301 | N/A | 2.54 |
| `all_parent` | **ceiling**: every position, band layers | 2.687 | +0.23 [+0.19, +0.26] | 0.356 | N/A | 2.37 |
| `bos_parent_alllayers` | position 0 at all 36 layers | 2.716 | -0.01 [-0.01, -0.00] | 0.301 | N/A | 2.57 |
| `calib_bias` | child logits + oracle bias (fit set) | 2.705 | +0.08 [+0.06, +0.09] | 0.315 | N/A | 2.54 |
| `calib_bias_temp` | bias + temperature | 2.685 | +0.24 [+0.22, +0.26] | 0.315 | N/A | 3.11 |

**Start-token state.** Parent norm (band median) 10515, child 10858; relative shift band median 0.034; norm ratio 1.03; cosine at layers 12/20/31: 1.000 / 1.000 / 1.000.
**First content token on the B1 prompts (layer 12).** Mean norm parent 83 → child 158; massive fraction 0.00 → 0.01.
**Calibration.** B3 bias norm 146.3, T 1.1; B1 bias norm 308.6, T 1.1.

## Multiplicity (BH q = 0.10 over the six pre-registered contrasts, bootstrap two-sided p)

| contrast | p | rejected |
|---|---|---|
| H5p:bos_minus_posrand | 0.0000 | True |
| H5p:bos_minus_calib | 0.0000 | True |
| H5p:pos1_minus_posrand | 0.0000 | True |
| H5:bos_minus_posrand | 0.0240 | True |
| H5:bos_minus_calib | 0.2950 | False |
| H5:pos1_minus_posrand | 0.0000 | True |

## Prediction grid (§11)

| id | prediction | readout | outcome |
|---|---|---|---|
| P1 | R(bos_parent) H5′ > H5 | B3 | moot (both hops REFUTED) |
| P2 | position-0 relative shift H4 < H5 < H5′ | job diagnostics | CONFIRMED |
| P3 (disclosed) | first-content-token relative shift H4 < H5 < H5′ | banks | REFUTED |
| P4 | R(bos_parent) at H4 < 0.25 | B3 | CONFIRMED |
| P5 | G1 passes; R(bos_random) < −0.5 at every hop | B3 | CONFIRMED |
| H_sink H5p | label per §6 | B3 | REFUTED |
| H_pos1 H5p | label per §6 | B3 | REFUTED |
| H_prior H5p | label per §6 | B3 | UNDECIDED |
| H_sink H5 | label per §6 | B3 | REFUTED |
| H_pos1 H5 | label per §6 | B3 | REFUTED |
| H_prior H5 | label per §6 | B3 | REFUTED |
| G4 ceiling H5p | R(all_parent) ≥ 0.5 | B3 | FAIL (R 0.4311186504943851) |
| G4 ceiling H5 | R(all_parent) ≥ 0.5 | B3 | pass (R 0.6291859956431239) |
| G4 ceiling H4 | R(all_parent) ≥ 0.5 | B3 | FAIL (R 0.22592263081525968) |

## Direction 2 — first-content-token shift from the STAGEDIFF banks (all six hops)

Bank position 0 is the first content token after the start token (the start token itself was never banked). Band-median relative shift of the mean state; norm ratio; cosine; massive fraction (share of windows whose position-0 norm exceeds 5× the median of positions 1..4).

| hop | rel. shift pos 0 | rel. shift pos 1..4 | norm ratio pos 0 | cos pos 0 | massive fraction parent → child |
|---|---|---|---|---|---|
| H1 C0→C1 | 0.992 | 0.362 | 0.02 | 0.521 | 1.00 → 0.00 |
| H2 C1→C2 | 0.190 | 0.103 | 1.14 | 0.991 | 0.00 → 0.04 |
| H3 C2→C3 | 0.749 | 0.289 | 1.62 | 0.869 | 0.04 → 0.05 |
| H4 C3→C4 | 1.555 | 0.227 | 2.22 | 0.933 | 0.05 → 0.10 |
| H5 C4→C5 | 0.244 | 0.287 | 1.18 | 0.996 | 0.10 → 0.11 |
| H5p C4→C6 | 0.966 | 0.240 | 1.83 | 0.988 | 0.10 → 0.12 |

## Figures

- `verdict/figures/F1_recovery_by_arm.png` — R per arm per hop (B3, B1), structured null dotted, full recovery dashed.
- `verdict/figures/F2_position0_state.png` — start-token state norm and relative shift by layer, parent vs child.
- `verdict/figures/F3_bank_shift.png` — Direction 2 (discovery, P3 disclosed).

## Provenance

Every number above is read from `results/verdict/verdict.json`, produced by `scripts/sinkpatch_verdict.py` from the cells' `per_item/` and `metrics.json`. Samples: `results/w7/<cell>/<n>/out/samples/`.
