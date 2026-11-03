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

## 2026-11-03 16:00 CST (22:00Z): the planted gate redefined per spec amendment 20 (before freeze 1a; no E1 forward exists)
Open question 1 is closed by amendment 20, and the job and the verdict now implement it. In the job, `planted` now writes 10 ā (`DOSE` 10; it was 100 ā). `planted_dose1` (ā) is the banked dose-1 read, reused. `planted_bos` and the `before_start` hook are removed. Two new side-J arms, `planted_same_layer_dose1` and `planted_same_layer_dose10`, write the same two values (the member's ā and 10 ā) into neuron (L, (a + 1) mod W) of the pole's own layer, stepping past the pole's two terms. The write goes through a pre-hook on layer L's down_proj. A forward hook asserts that down_proj received the value, and the job asserts the call count equals the number of batches. a_P is read from layer L's gate and up projections, which come before this write. Where the unexcluded cross set holds a B_t member, the job asserts that `J_single` is that set's largest-|ā| B_t member. The npz meta and the metrics pair record gain `same_layer_neuron`; the bank format is otherwise unchanged. metrics.json `gates.planted` now holds: the share of gated sides that pass, the line 0.9, `n_sides`, `n_sides_excluded`, the dose-1 and dose-10 medians, the failing input's share and its max |Δa_P|, and one row per side. The verdict recomputes the same gate from the npz. It exposes `--failing-input planted_same_layer` (replacing `planted_bos`) and prints a `GATE planted sides` line.
Readings: (1) "pair side" is read as side J of each pair, where the planted arms are read and the dose-1 read is banked. Side O reads no planted arm. (2) |Δa_P| on a side is the mean over its contexts of |a_P after − a_P before|, divided by the side's max |a_P before|. These are the identity tolerance's units (amendment 22), so the floor is 10 × 1e-6. (3) A side is gated when its `J_members` set (the B_t members of the unexcluded cross set) is not empty. The planted arms are still read on every side J; the sides with no member are counted and left out of the gate. (4) A failing gate cancels every rule (exit 4), as before.
Dry run: count_reads gains one readout per pair: 12,493 asked, 11,254 readouts, 29.2 M tokens, 35 min of job wall. On the tiny model the dry run asserts that both same-layer arms leave a_P exactly unchanged on all 6 pairs. In the constructed bank, dose 1 falls by 0.02, dose 10 by 0.2 and the same-layer arms by 0. Three new exits are checked. Exit 1: the same-layer arms are given the dose arms' falls (a failing input that does not fail). Exit 4: dose 10 falls by 0.01, below dose 1 (the order condition). Exit 4: under `--failing-input planted_same_layer`. The dry-run figure was regenerated; its content is unchanged, because it does not draw the planted gate. Full output: `results/e1/dryrun/dryrun_e1_stdout.txt`. The new gate lines, verbatim:
```
  tiny GATE planted: 1.0000 -> pass (failing input the same two writes into neuron (L, (a + 1) mod W) of the pole's own layer: 0.0000 -> fails)
  tiny GATE planted sides: 2 side-J sides with a B_t member in the cross set, 4 without (excluded); median |Δa_P| dose 1 3.107e-02, dose 10 5.297e-01 (line 10 x 1e-6); failing input max |Δa_P| 0.0
   GATE planted: 1.0000 -> pass (failing input the same two writes into neuron (L, (a + 1) mod W) of the pole's own layer: 0.0000 -> fails)
   GATE planted sides: 2 side-J sides with a B_t member in the cross set, 4 without (excluded); median |Δa_P| dose 1 1.645e-02, dose 10 1.645e-01 (line 10 x 1e-6); failing input max |Δa_P| 0.0
   FAILING_INPUT planted_same_layer: gate planted failed, as it must; rules cancelled
EXITS: {"green": 0, "incomplete": 5, "known_off": 3, "failing_input_does_not_fail": 1, "planted_dose10_below_dose1": 4, "room_0.02": 4, "identity_one": 4, "known_inverted": 3, "planted_same_layer": 4, "resample_2abar": 4, "samples_missing": 4}
INSTRUMENTS_DRYRUN_E1_OK
```
The verdict on the constructed bank under `--failing-input planted_same_layer` (exit 4):
```
GATE planted: 0.0000 -> FAIL (failing input the same two writes into neuron (L, (a + 1) mod W) of the pole's own layer: 0.0000 -> fails)
GATE planted sides: 2 side-J sides with a B_t member in the cross set, 4 without (excluded); median |Δa_P| dose 1 1.645e-02, dose 10 1.645e-01 (line 10 x 1e-6); failing input max |Δa_P| 0.0
FAILING_INPUT planted_same_layer: gate planted failed, as it must; rules cancelled
VERDICT_E1 exit 4
```
On the tiny model the four gated quantities are real readouts. On the constructed bank they are set by construction: the same-layer falls are 0, so Δ = 0 exactly.
