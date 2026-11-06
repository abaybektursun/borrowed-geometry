# N6 state, 2026-11-06T15:50Z

**Amendment A1 is in and frozen (`n6-freeze-1a`); L1-02 is launching; L2 is not ready and launches only on the head's word.**
G-POLE's tolerance is 0.05 (spec §14 A1; all 197 L1-01 values in `diag/L1-01/A1_g_pole_197.tsv`).

| item | state |
|---|---|
| freeze 1 | tag `n6-freeze-1` (tag object `9f9c3b040`) on `743d22324`, 2026-11-06T15:13:49Z |
| L1-01 | `i-075cff985f3d39f3e`; G_SAME, G_REV, K1, K2 pass; G_POLE 0.01506 against 0.01: stopped, DOES NOT COUNT (`diag/L1-01/cause.md`); 0.176–0.179 GPU-h, $0.39–0.40 |
| amendment A1 | commit `e5c5f21f2`: G-POLE tolerance 0.05; the job writes `g_pole.npz` and `measured.peak_mem_gib`; stage-2 file `pairs_L2.json`; the two-path rule in `N6_OFFLINE_GATE.md` §6; dry run `N6_DRYRUN_OK` 83 checks |
| freeze 1a | tag `n6-freeze-1a` (tag object `ba2674cc5`) on `e5c5f21f2`, 2026-11-06T15:48:33Z |
| L1-02 | prefix `results/next_n6/L1-02/` (fresh; `steps.json` uploaded 15:48:54Z, byte-equal to `next_n6_L1.json`); launch under the capacity rule, `--budget-min 53` |
| S3 inputs | `results/next_n6/inputs/{pairs.json, e1_known.json}` re-downloaded 15:48Z: sha256 equal to `INPUT_SHA["L1"]` (2 of 2) |

## After L1-02 (each script takes the bank directory; defaults now `banks/L1-02`)

1. Pull `colnorms.npy`, `energies.npy`, `g_pole.npz`, `metrics.json`, `edits.jsonl`, `samples/` to `studies/next/n6/banks/L1-02/`.
2. `PYTHONPATH=. python3 studies/next/n6/samples/raw_examples_l1.py studies/next/n6/banks/L1-02` → `samples/raw_examples_L1.{json,md}`.
3. `PYTHONPATH=. python3 -m infra.pg.n6 final --pairs studies/next/n6/pairs.json --l1 studies/next/n6/banks/L1-02 --out
   studies/next/n6/pairs_L2.json` (the name the L2 job fetches from `inputs_L2/`), then `PYTHONPATH=. python3
   studies/next/n6/stage2_check.py studies/next/n6/banks/L1-02 studies/next/n6/pairs_L2.json studies/next/n6/stage2_check.json`.
4. `PYTHONPATH=. python3 studies/next/n6/projection_l1.py --launch <LaunchTime> --end <STATUS time> --bank
   studies/next/n6/banks/L1-02` → `projection_L1.json` (L2's center, high, hard kill, job `--budget-min`).
5. The L2 commands written here; freeze 1b (`INPUT_SHA["L2"]`, `next_n6_L2.json`) waits for the head.
