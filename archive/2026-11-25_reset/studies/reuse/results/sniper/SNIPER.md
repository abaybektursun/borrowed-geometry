# REUSE sniper S1–S2: instrument check on OLMo-3 7B at T_15 and T_10

The instrument has room. Applied as SPEC §2 states them, the rules give **m = 20** (median own fall at m 20 is 0.356 direct and 0.470
gradient, both ≥ 0.25), **ranking = gradient × activation** (0.470 > 0.356 at m 20), and **mean replacement** (ā_k is available at both
loads). Every gate passed and its failing input failed. Use: 0.146 GPU-h (launch 07:38:39Z to STATUS 07:47:26Z, 2026-11-01). Before
freezing, read §8: the rule's choice (m 20, gradient) is a configuration that S1 and S2 measured less completely than m 50 direct.

Artifacts: `studies/reuse/results/sniper/1/` (pulled from `s3://pg-lineage-769063704696/results/reuse/sniper/1/out/`). Below, `s1/` means
`studies/reuse/results/sniper/1/s1/`. S1 = T_15 (`stage1-step1413814`), S2 = T_10 (`stage1-step100000`). These are instrument numbers on 6
jobs chosen for the sniper; they decide no hypothesis. `1/pipeline_status.json` shows both steps `ok`; STATUS is `exit=0`.

## 1. Run and items

- One `g6e.2xlarge` (`i-0a0b4878708cfcf40`), pipeline `infra/aws_pg/steps/reuse_sniper.json`, `--no-weights`, budget 75 min. Watch elapsed
  518 s; STATUS LastModified 07:47:26Z; 527 s from launch = **0.146 GPU-h**. `pg ps` empty after.
- Items `studies/reuse/inputs/sniper_items.json`, sha256 `a5d212c8…2218` (in each `metrics.json` as `items_sha256`).
- **Sniper jobs, to exclude from the primary set:** `L09N7823+:c3`, `L07N7004-:c0`, `L21N3982+:c2`, `L12N8337-:c1`, `L27N8796+:c2`,
  `L27N7794+:c4`. All born T_10, O* has a ceiling split, 7–10 contexts in J. SPEC §4 pool from j4c_items: 87 / 110 / 115 by tercile,
  312 in all (`sniper_items.json` → `selection`).
- Planted pairs `PL05_00`, `PL15_00`, `PL26_00` (J capped at 12). Ceiling splits: `L07N7004-:c0` (17/17), `L12N8337-:c1` (17/16),
  `L27N8796+:c2` (8/7).

## 2. Gates, each with its failing input

| gate | S1 T_15 | S2 T_10 | failing input, S1 / S2 | artifact |
|---|---|---|---|---|
| Known number, median \|a_ours − a_bank\| / max\|a_bank\|, 16 contexts × 3 poles, ≤ 1e-2 | **0** | **7.7e-4** | previous grid checkpoint's bank: 0.195 / 0.147 (fails, as it must) | `s1/metrics.json`, `s2/metrics.json` → `known_number` |
| Completeness (UNITE's), ≤ 1e-2 | 1.03e-3 | 1.28e-3 | column from the wrong layer: 0.324 / 0.241 | `→ completeness` |
| Identity, S empty (hooks on every layer below L, nothing written), \|Δ\| ≤ 1e-3 on every context | **max \|Δ\| 0.0** on 204 contexts; max \|a_before − a_after\| 0.0 | **0.0** on 50 | own drivers m 50 direct: 204/204 and 50/50 contexts over 1e-3, median \|Δ\| 0.580 / 0.585 | `→ identity` |
| Replacement reaches down_proj | asserted on every ablated forward (hook on down_proj's input checks the values, exact in bf16) | same | — | `infra/pg/reuse_ablate.py` `replaced` |

## 3. S1, T_15: falls per job (fraction of a_P; mean over contexts with a_P > 0)

From `s1/metrics.json` → `jobs.<job>.falls`, `.I`, `.s`, `.cancel`; per-context values in `s1/falls/<pole>__c<c>.npz`.
I = cross / own; s = |D(J) ∩ D(O*)| / m; cancelled = own < 2 |random| or under 3 positive contexts.

| job | L | n_J | ranking | m | own | cross | random | I | s | cancelled |
|---|---|---|---|---|---|---|---|---|---|---|
| L09N7823+:c3 | 9 | 8 | direct | 20 | 0.287 | 0.128 | 0.013 | 0.445 | 0.35 | no |
| | | | direct | 50 | 0.422 | 0.277 | 0.043 | 0.655 | 0.42 | no |
| | | | direct | 100 | 0.549 | 0.325 | 0.038 | 0.591 | 0.34 | no |
| | | | grad | 20 | 0.418 | 0.440 | 0.035 | 1.053 | 0.60 | no |
| | | | grad | 50 | 0.547 | 0.427 | 0.044 | 0.781 | 0.48 | no |
| | | | grad | 100 | 0.661 | 0.448 | 0.070 | 0.678 | 0.31 | no |
| L07N7004-:c0 | 7 | 8 | direct | 20 | 0.587 | 0.433 | −0.003 | 0.737 | 0.55 | no |
| | | | direct | 50 | 0.712 | 0.473 | 0.033 | 0.665 | 0.36 | no |
| | | | direct | 100 | 0.814 | 0.533 | 0.032 | 0.655 | 0.27 | no |
| | | | grad | 20 | 0.585 | 0.407 | 0.034 | 0.696 | 0.55 | no |
| | | | grad | 50 | 0.739 | 0.522 | 0.038 | 0.706 | 0.48 | no |
| | | | grad | 100 | 0.828 | 0.564 | 0.046 | 0.681 | 0.31 | no |
| L21N3982+:c2 | 21 | 8 | direct | 20 | 0.414 | 0.175 | 0.001 | 0.424 | 0.35 | no |
| | | | direct | 50 | 0.638 | 0.334 | 0.026 | 0.523 | 0.32 | no |
| | | | direct | 100 | 0.726 | 0.436 | 0.098 | 0.600 | 0.35 | no |
| | | | grad | 20 | 0.523 | 0.327 | 0.030 | 0.625 | 0.40 | no |
| | | | grad | 50 | 0.619 | 0.347 | 0.111 | 0.560 | 0.32 | no |
| | | | grad | 100 | 0.720 | 0.455 | 0.124 | 0.633 | 0.32 | no |
| L12N8337-:c1 | 12 | 10 | direct | 20 | 0.860 | 0.786 | 0.002 | 0.913 | 0.55 | no |
| | | | direct | 50 | 0.951 | 0.792 | −0.035 | 0.833 | 0.40 | no |
| | | | direct | 100 | 0.951 | 0.805 | −0.027 | 0.846 | 0.35 | no |
| | | | grad | 20 | 0.790 | 0.733 | 0.075 | 0.928 | 0.50 | no |
| | | | grad | 50 | 0.905 | 0.791 | 0.071 | 0.875 | 0.32 | no |
| | | | grad | 100 | 0.906 | 0.815 | 0.076 | 0.899 | 0.28 | no |
| L27N8796+:c2 | 27 | 9 | direct | 20 | 0.222 | 0.133 | 0.045 | 0.599 | 0.45 | no |
| | | | direct | 50 | 0.456 | 0.318 | 0.102 | 0.698 | 0.42 | no |
| | | | direct | 100 | 0.560 | 0.355 | 0.096 | 0.635 | 0.40 | no |
| | | | grad | 20 | 0.126 | 0.218 | 0.138 | 1.736 | 0.05 | **yes** |
| | | | grad | 50 | 0.257 | 0.297 | 0.140 | 1.158 | 0.12 | **yes** |
| | | | grad | 100 | 0.346 | 0.342 | 0.161 | 0.990 | 0.14 | no |
| L27N7794+:c4 | 27 | 7 | direct | 20 | 0.299 | 0.049 | 0.002 | 0.164 | 0.05 | no |
| | | | direct | 50 | 0.457 | 0.109 | 0.016 | 0.238 | 0.14 | no |
| | | | direct | 100 | 0.592 | 0.187 | 0.125 | 0.316 | 0.16 | no |
| | | | grad | 20 | 0.417 | 0.184 | 0.143 | 0.441 | 0.20 | no |
| | | | grad | 50 | 0.534 | 0.212 | 0.141 | 0.396 | 0.20 | no |
| | | | grad | 100 | 0.680 | 0.265 | 0.148 | 0.389 | 0.22 | no |

Medians over the 6 jobs (`s1/metrics.json` → `summary.by_ranking_m`):

| ranking | m | own | cross | random | I | s | cancelled |
|---|---|---|---|---|---|---|---|
| direct | 20 | 0.356 | 0.154 | 0.002 | 0.522 | 0.40 | 0/6 |
| direct | 50 | 0.548 | 0.326 | 0.030 | 0.660 | 0.38 | 0/6 |
| direct | 100 | 0.659 | 0.395 | 0.067 | 0.617 | 0.35 | 0/6 |
| grad | 20 | 0.470 | 0.367 | 0.055 | 0.812 | 0.45 | 1/6 |
| grad | 50 | 0.583 | 0.387 | 0.091 | 0.744 | 0.32 | 1/6 |
| grad | 100 | 0.700 | 0.452 | 0.100 | 0.679 | 0.30 | 0/6 |

D_foreign at m 50 (Q from `s1/foreign.json`; `jobs.<job>.foreign_contrast`):

| job | Q | foreign direct | cross − foreign, direct | foreign grad | cross − foreign, grad |
|---|---|---|---|---|---|
| L09N7823+:c3 | L09N8024+ | 0.004 | 0.273 | 0.288 | 0.139 |
| L07N7004-:c0 | L07N8409- | 0.111 | 0.362 | 0.192 | 0.330 |
| L21N3982+:c2 | L21N6379+ | 0.128 | 0.205 | 0.172 | 0.175 |
| L12N8337-:c1 | L12N9261- | 0.187 | 0.605 | 0.260 | 0.531 |
| L27N8796+:c2 | L27N7794+ | 0.069 | 0.249 | 0.150 | 0.147 |
| L27N7794+:c4 | L27N8796+ | 0.140 | −0.031 | 0.182 | 0.030 |
| median | | 0.120 | 0.261 | | 0.161 |

Absolute a_P (mean over J, `falls.identity.a_before_mean`, and after own m 50 direct): L09N7823+ 1.06 → 0.62; L07N7004- 1.46 → 0.47;
L21N3982+ 12.38 → 4.53; L12N8337- 1.20 → −0.01; L27N8796+ 10.36 → 5.60; L27N7794+ 11.36 → 6.12.

## 4. S2, T_10 (the jobs' birth checkpoint), m 50

From `s2/metrics.json`; per context in `s2/falls/`.

| job | own direct | cross direct | random direct | I direct | foreign direct | own grad | cross grad | random grad | I grad | foreign grad |
|---|---|---|---|---|---|---|---|---|---|---|
| L09N7823+:c3 | 0.203 | 0.050 | −0.013 | 0.244 | −0.000 | 0.075 | −0.080 | 0.019 | −1.068 | −0.006 |
| L07N7004-:c0 | 0.773 | 0.276 | 0.000 | 0.357 | 0.004 | 0.767 | 0.331 | −0.005 | 0.432 | 0.016 |
| L21N3982+:c2 | 0.567 | 0.318 | 0.038 | 0.561 | 0.029 | 0.648 | 0.364 | 0.003 | 0.561 | 0.142 |
| L12N8337-:c1 | 0.849 | 0.802 | −0.011 | 0.944 | 0.100 | 0.814 | 0.762 | 0.010 | 0.936 | −0.002 |
| L27N8796+:c2 | 0.460 | 0.276 | 0.031 | 0.599 | 0.094 | 0.543 | 0.304 | 0.007 | 0.559 | 0.101 |
| L27N7794+:c4 | 0.653 | 0.146 | 0.010 | 0.224 | −0.025 | 0.647 | 0.153 | −0.012 | 0.237 | 0.066 |
| median | 0.610 | 0.276 | 0.005 | 0.459 | 0.016 | 0.647 | 0.317 | 0.005 | 0.495 | 0.041 |

No job cancelled at T_10 under either ranking. a_P at T_10 is 2–3× its T_15 value on all six jobs (e.g. L21N3982+ 33.2 at T_10 against
12.4 at T_15). Under the gradient ranking L09N7823+ has own fall 0.075 at T_10 (direct 0.203), so its I of −1.07 is a ratio over a small own fall.

## 5. References: planted and ceiling I, m 50 direct, T_15

From `s1/metrics.json` → `planted`, `ceiling`, `summary`.

| reference | own | cross | random | I | s |
|---|---|---|---|---|---|
| PL05_00 | 0.685 | 0.022 | 0.027 | **0.032** | 0.00 |
| PL15_00 | 0.347 | 0.101 | 0.119 | **0.292** | 0.02 |
| PL26_00 | 0.354 | 0.101 | 0.005 | **0.287** | 0.14 |
| PL05_00, labels shuffled | 0.357 | 0.320 | — | 0.894 | 0.48 |
| PL15_00, labels shuffled | −0.103 | −0.162 | — | 1.580 (a ratio of two negative falls) | 0.40 |
| PL26_00, labels shuffled | 0.342 | 0.238 | — | 0.695 | 0.28 |
| ceiling L07N7004-:c0, side 2 (17) | 0.661 | 0.628 | — | **0.950** (side 1: 0.935) | 0.72 |
| ceiling L12N8337-:c1, side 2 (16) | 0.879 | 0.875 | — | **0.996** (side 1: 0.994) | 0.78 |
| ceiling L27N8796+:c2, side 2 (7) | 0.454 | 0.343 | — | **0.756** (side 1: 0.875) | 0.50 |

Room gate as SPEC §5 writes it, on these references: median I_ceil 0.950 − 95th percentile of planted I 0.292 = **0.659**. Its failing
input (planted labels shuffled within pair): 0.950 − 1.511 = **−0.561**, which fails, as it must. Bootstrap SD of the room value over the
3 ceilings and 3 planted pairs (2,000 draws, seed 0) = 0.106, so m_r = 2 × SD = 0.211 (computed offline from `summary.ceiling_I` and
`summary.planted_I`; three values per reference make this SD a rough number).

## 6. Zero against mean replacement, own m 50 direct (S1)

Median over jobs: mean 0.548, zero 0.542 (`summary.zero_vs_mean_own_direct_m50`). Per job (mean / zero): 0.422 / 0.462, 0.712 / 0.745,
0.638 / 0.622, 0.951 / 0.952, 0.456 / 0.328, 0.457 / 0.448. ā_k is near 0 beside the a_k of the ablated neurons at these contexts (samples:
r ≈ 0.001–0.08 against |a_k| ≈ 0.2–15), so the two replacements differ little except on L27N8796+.

## 7. Linearity (direct sum against the observed change), non-identity arms of pole units

`s1/metrics.json` → `linearity`, rows in `s1/linearity.jsonl`; S2 likewise.

| fit | S1 slope | S1 R² | S2 slope | S2 R² |
|---|---|---|---|---|
| Δa_P against Σ_{k∈S} A_k(x), raw (n 1,214 / 400) | 0.613 (intercept 0.544) | 0.792 | 0.691 (intercept 0.602) | 0.843 |
| Δa_P against Σ A_k with a_k − r_k | 0.631 | 0.779 | 0.774 | 0.859 |
| Δg against the direct-path g prediction | 0.718 | 0.767 | 0.812 | 0.785 |
| Δu against the direct-path u prediction | 0.949 | 0.842 | 0.986 | 0.861 |
| fall against Σ A_k / a_P(x), scale-free (offline from `falls/L*.npz`) | 0.502 (intercept 0.138) | 0.831 | 0.574 | 0.796 |

The raw fit pools jobs whose a_P differs tenfold (1–2 at L 7–12, 10–16 at L 21–27), so the scale-free row is the readable one: the direct
sum carries about half of the fall, and R² is about 0.8. Through u the direct path is nearly the whole change (slope 0.95–0.99); through g
it is 0.72–0.81. For the random arms alone R² is 0.04 (S1) and for the foreign arms 0.34: their falls are mostly not through the direct path.
This is the UNITE postmortem number SPEC §7 asks for.

## 8. Freeze recommendations, each as the spec's rule gives it

| TO FREEZE | rule | S1 value that sets it | recommendation |
|---|---|---|---|
| m (§2) | smallest of 20, 50, 100 with median own fall ≥ 0.25 at T_15 | m 20: direct 0.356, gradient 0.470 | **m = 20** |
| ranking (§2) | larger median own fall at the frozen m; tie to direct | m 20: gradient 0.470 > direct 0.356 | **gradient × activation** |
| replacement (§2) | mean stays unless ā_k is unavailable | ā_k finite at both loads, 200 e1 positions (`s1/abar.npz`, `s2/abar.npz`); zero 0.542 vs mean 0.548 | **mean** |
| positive-control floor (§5) | median own fall at the frozen m ≥ 0.25; failing input R under half of own | m 20 gradient: own 0.470, R 0.055 (< 0.235); m 20 direct: 0.356, R 0.002 | **0.25 has room** at T_15 |
| room margin (§5) | median I_ceil − p95 planted I ≥ max(0.20, 2 × bootstrap SD) | 0.659 against line 0.211; shuffled-label failing input −0.561 | **room exists** at m 50 direct; margin 0.211 from 3 + 3 references |

Facts the coordinator should weigh before committing these, without changing the rules:

1. The references were read at m 50 direct only (as the task set the arms), and S2 ran m 50 only. So at the rule's choice (m 20, gradient):
   the room gate, the planted and ceiling I, and the birth-checkpoint positive control are **not measured**.
2. Under the gradient ranking the random-matched fall is larger (median 0.055 at m 20 against 0.002 direct), and one job, L27N8796+:c2, is
   cancelled at m 20 and m 50 (own 0.126 and 0.257 against random 0.138 and 0.140). Under direct no job is cancelled at any m.
3. At T_10 the gradient ranking gave own fall 0.075 for L09N7823+ (direct 0.203). Medians at T_10, m 50: own 0.647 gradient, 0.610 direct.
4. The overlap share s is 0.40–0.45 at m 20 (median), against 0.32–0.38 at m 50: the smallest m does not give the smallest overlap.

## 9. Throughput

| step | tokens forwarded | readout forwards | units tokens/s | download / load | wall after load |
|---|---|---|---|---|---|
| S1 T_15 | 684,156 | 1,802 | 14,262 | 133.9 s / 47.4 s | 103.7 s |
| S2 T_10 | 361,371 | 500 | 13,637 | 148.3 s / 4.9 s | 32.8 s |

(`metrics.json` → `tokens_forwarded`, `forwards`, `units_tokens_per_second`, `download.seconds`, `load_s`, `timing_s`; transformers 5.9.0,
torch 2.12.0+cu130, NVIDIA L40S.) The two loads and downloads are most of the 0.146 GPU-h.

## 10. Readings of the spec taken in the code

Listed in `studies/reuse/JOURNAL.md` (2026-11-01): BOS is left out of the ablation and of the gradient sum; a job's fall is the mean over
contexts with a_P > 0; R is drawn per ranking and excludes neurons already picked; Q's largest job is the largest cluster the items name;
ceiling read both directions on full sides; the room gate's failing input (shuffled labels) was run on the planted pairs.

Samples: `s1/samples/arms.jsonl` and `s2/samples/arms.jsonl` hold, per job and arm, every context's prompt as forwarded (BOS + 256 tokens),
marked token, a_P before and after, and the five ablated neurons with the largest |A_k| with a_k and r_k. Example, L12N8337-:c1, own m 50
direct, T_15: marked token `...` ("…as a title which was also removed..."), a_P 1.643 → 0.108, top ablated L11 N4520 (A 0.581, a −0.638);
the same context under random-matched R: 1.643 → 1.465; under D_foreign: 1.643 → 1.517.
