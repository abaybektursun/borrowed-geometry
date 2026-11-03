# BUILD_NOTES_e1 (builder-E1, branch research/inst-e1, 2026-11-03)

## What was built
- `infra/pg/instruments_values.py`: the capture X [200, 31, W] through `background_mean_a`'s path (`unite_route.capture`), mean asserted equal to ā (|d| ≤ 1e-5 (1 + |ā|); failing input: the mean over the first 100 positions). It also builds the median table and four seeded resample tables. Any table is written through `ablation_dict(S, "mean", table)` (zero goes through its zero branch). It also builds the constant-ā and constant-2ā resample tables. `selfcheck()`.
- `infra/pg/instruments_linear.py`: c is `unite_route.attribution` with a = 1, and A = a ⊙ c is asserted to 1e-5 of max |A| on every item. Failing input: c built with the next layer's s_l. The predicted fall is Σ(a_k − v_k) c_k, in the measured fall's sign, averaged as `job_fall` averages. `selfcheck()`.
- `infra/aws_pg/jobs/instruments_e1.py`: a subclass of `jobs/reuse_birth.Job`, so the load, known number, ā, B_t, captures and caps are SPEC4's code. Pass 1 reads all 56 pairs' side J under mean (own, cross and random, u and e), then writes `known_number` and `room` into metrics.json. Pass 2 reads the rest of each pair: 7 values on 7 sets per side; on side J also inv, resconst, planted, planted_bos, dose-1 and identity_fail. Then the 150 cases: 6 sets × 7 values. Banks per item, plus values.npz and samples/e1.jsonl (48 lines). It asserts identity, resample_known, capture, coefficient and exclusion. The known number, room and planted gates are left to the verdict.
- `studies/instruments/scripts/build_items_e1.py` writes `inputs/e1_items.json` (sha256 21b132a0…). It holds the 56 pairs and 150 cases from birth_items.json (asserted equal to verdict_birth.json pairs_T15 and cases.primary_T15, with SPEC4's per-item numbers), the known block, the targets with their exact values (0.16296, 0.06459, 0.29356), SPEC4's B_t, and the regime split. A manifest with every input's hash is written beside it.
- `studies/instruments/scripts/verdict_e1.py`: gates with failing inputs (known_inverted, identity_one, resample_2abar, planted_bos, samples_missing); R1, R1z, R1m, R2; reported R3, R4 (members, own, pooled), A1, the members ratio, the draw median, the regime split, side O and both sides, and agreement with SPEC4 and SPEC6. Exits 0/4/5/1/3. N uses `verdict2.planted_ref` unchanged.
- `studies/instruments/scripts/figures_e1.py` draws panels a to c (the dry-run figure is in `results/e1/dryrun/figures/`). `infra/aws_pg/steps/instruments_e1.json` has one step, `t15`.
- Size: 11,198 readouts (12,437 asked, at most 1,239 from the cache), 29.0 M + 1.05 M tokens. At SPEC6's measured L40S rate (16,634 tokens/s) that is about 30 min of units and 34 min of job wall. This is under the 120-min flag, so no arm is dropped.

## Dry run (`python -m infra.aws_pg.jobs.instruments_dryrun_e1 --out <dir>`). Full output: `results/e1/dryrun/dryrun_e1_stdout.txt`. Lines verbatim:
```
TINY JOB: 6 pairs, 6 cases on a 6-layer bf16 OLMo 3; readouts 606 + 254 from the cache = count_reads 860; identity 0.0, resample known 0.0, capture 0.0e+00, A = a ⊙ c to 1.3e-07, draws = an independent capture's X[index], B_t agreement 1.0, 48 sample lines; null_level = verdict2.planted_ref; known numbers = the npz recount
  tiny GATE planted: 0.0540 -> FAIL (failing input the write at positions < the window start only: 0.0082 -> fails)
  tiny VERDICT_E1 exit 4
   GATE known_number: {N_mean_unexcluded 0.2080, N_mean_excluded 0.0680, I_excluded_mean 0.3100} -> pass (failing input N(mean, e) with the exclusion mask inverted (sets ranked among B_t members only): 0.9000 -> fails)
   GATE identity: 0.0000 -> pass (failing input own_u's first member written at ā in place of the empty set: 0.0100 -> fails)
   GATE resample_known: 0.0000 -> pass (failing input the constant vector 2ā in place of ā: 0.2000 -> fails)
   GATE planted: 1.4000 -> pass (failing input the write at positions < the window start only: 0.0002 -> fails)
   GATE room: 0.1400 -> pass (failing input none)
   GATE samples: 48 -> pass (failing input the samples file absent: 0 -> fails)
   GATE exclusion: 0 -> pass (failing input the unexcluded (u) sets in place of the excluded ones: 20 -> fails)
   GATE capture: 0.0000 -> pass (failing input the mean over the first half of the positions: 0.0116 -> fails)
   GATE coefficient: 0.0000 -> pass (failing input c with the next layer's scale: 7.9310 -> fails)
   RULE R1: 0.1300 [0.1300, 0.1300] n 6 -> H_value holds, H_set refuted
   RULE R2: 0.0200 [0.0200, 0.0200] n 6 -> the two routes agree
EXITS: {"green": 0, "incomplete": 5, "known_off": 3, "failing_input_does_not_fail": 1, "room_0.02": 4, "identity_one": 4, "known_inverted": 3, "planted_bos": 4, "resample_2abar": 4, "samples_missing": 4}
INSTRUMENTS_DRYRUN_E1_OK
```

## Deviations and readings of the spec
1. N(v, e) is SPEC4's null on side J (cross D(O) over own D(J); terciles weighted 1/3). That is how 0.163 and 0.065 were measured. §3.1's "both sides read" is taken to mean both falls read under v. Side O and the two-side mean are banked and reported.
2. Resample uses one table per seed. Within a draw, a neuron gets the same value in every set and context. "One draw per forward" is read as one draw per readout.
3. Planted: the member is the unexcluded cross set's single largest-|ā| member (`reuse_generic.single_largest`). "Moves a_P" means the median |relative change| over contexts with a_P > 0. The gate passes when the median over pairs of that change / (10 × own_u's median fall) is > 1.
4. Inverted mask: sets are ranked among B_t members only, capped at min(50, the members below the pole). The 18 layer-5 pairs have no member below the pole, so N_inv is read on terciles 1 and 2.
5. The identity and resample tolerances are relative to the side's max |a_P before|, because a per-context ratio is undefined at a_P near 0.
6. A failed room gate cancels R1, R1z, R1m and the regime split only. Any other failed gate cancels every rule. Under `--failing-input`, a target that fails as it must gives exit 3 (known) or 4.
7. Cases: differences (R2, R3) use the cases live under both conditions. R4 uses relative falls; the resample point is the mean of x and of y over the four draws.
8. Amendment 6: the bank's `density` is not the share the brief names. Per pole (neuron × sign) it is a count: the tokens of that sign in the bin holding 0.01 × the pole's top-1 |a| and above (manifest density_rule). The regime therefore uses density_share: the tokens of both signs in the bin holding q999/10 and above, over all tokens, with q999 taken from the merged histogram (40 bins per decade). Sparse means density_share < 0.05. All 3,412 of SPEC4's B_t are classified, and the bank's own count and share are stored beside it.

## Open questions
1. **The planted gate may be unreachable as written.** It needs a relative a_P change above 10 × the own fall (about 5 when the own fall is near 0.5). The post-feedforward RMSNorm rescales a 100ā write. On the tiny model the gate read 0.054 of its line. The registered failing input (a write at the BOS position) reaches the marked token through attention, so "no effect" is not guaranteed. A failed gate cancels every rule (exit 4). The dose-1 read is banked, so a pre-freeze amendment can change the rule without compute, for example to "planted |fall| > 10 × dose-1 |fall|".
2. **The regime split will likely give no sparse reading.** Of the 34 members SPEC6 saw in the pairs' side-1 cross sets, 31 are dense (density_share 0.06 to 0.996). Applying the regimes to SPEC6's sets projects 30 dense-only pairs, 3 mixed and 0 sparse-only. Only the dense group reaches 10 pairs.
3. The runner must upload `inputs/e1_items.json` to `s3://pg-lineage-769063704696/results/instruments/inputs/e1_items.json` and the steps file to the run prefix before launch. The job's B_t is compared with SPEC4's (Jaccard in metrics.json).
