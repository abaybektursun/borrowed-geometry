# N6 state, 2026-11-06T15:35Z

**L1-01 stopped at G-POLE and does not count; L2 is not ready; the next step is the head's decision on G-POLE.** The worst
pole was 0.01506 against the tolerance 0.01 (`diag/L1-01/metrics.json` → `gates.G_POLE`; cause in `diag/L1-01/cause.md`).

| item | state |
|---|---|
| freeze 1 | tag `n6-freeze-1` (tag object `9f9c3b040`) on `743d22324`, 2026-11-06T15:13:49Z; recorded in spec §0 by `e05b11ccc` |
| L1-01 | `i-075cff985f3d39f3e`, g6e.2xlarge, 15:18:53Z to 15:29:25–15:29:36Z; G_SAME, G_REV, K1, K2 pass; G_POLE fails; 0.176–0.179 GPU-h, $0.39–0.40 |
| banks of L1 | none: the job stopped before the column norms, the energies and every fp32 number |
| stage 2, `pairs_final.json`, the ten raw examples' L1 fields, L2's projection and commands | not done; each needs L1's banks |
| S3 | `results/next_n6/inputs/` holds the L1 inputs (sha256 verified); `results/next_n6/L1-01/` is used; the next attempt is `L1-02` |

## Decision needed from the head

G-POLE's tolerance 1e-2 was set for a bit-identical recompute. The recompute on prefixes is bit-identical for 156 of 197
poles and differs at bf16 level for 41 (up to 0.015). The failing input sits at 0.92. The options are listed in
`diag/L1-01/cause.md` (raise the tolerance by a dated amendment; recompute in the harvest's shapes; use M2's p99
statistic). Each changes the frozen code or a registered threshold, so it needs `n6-freeze-1a` and a new attempt `L1-02`.

## Prepared for after L1 (committed, not yet run on L1 data)

- `studies/next/n6/stage2_check.py`: after `PYTHONPATH=. python3 -m infra.pg.n6 final --pairs studies/next/n6/pairs.json
  --l1 studies/next/n6/banks/<attempt> --out studies/next/n6/pairs_final.json`, it writes `stage2_check.json`: balance
  per quantity, the count per half, and the registered failing input (A14's planted age-dependent column norm) on the real
  arrays. On planted arrays in the scratchpad it gave 47 pairs (24 freeze, 23 test); the planted failing input stopped.
  That run is a code check, not data.
- `studies/next/n6/samples/raw_examples_l1.py`: fills the ten raw examples' pending fields from L1's records
  (`raw_examples_L1.{json,md}`).
- `studies/next/n6/projection_l1.py`: L2's projection at L1's measured edit rate, the hard kill and the job's
  `--budget-min` (`projection_L1.json`). Each script takes the bank directory as an argument (default `banks/L1-01`).
