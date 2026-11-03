# BUILD_NOTES_e3 (builder-E3, branch research/inst-e3, 2026-11-03)

## What was built
- `scripts/build_items_e3.py` → `inputs/e3_items.json` (sha256 5914e374ab73…) and `inputs/manifest_e3_8d5414920756.json`. The union of primary, fresh, third, dating and low-layer poles is 391. The 38 layer-0 poles are dropped, leaving 353 poles and 17,650 captures. By source: primary 115, fresh 68, third 74, dating 183, low-layer 96. By band: layers 1–3 have 126 (96 low-layer bank, 30 W4 third set); layers 4–31 have 227. Every pole has a second clusterer sample. |C| ranges from 1 to 11 (median 4); 2 poles have one cluster and 6 have an echo cluster. Every input is hashed.
- `infra/aws_pg/jobs/instruments_e3.py`: one T_15 load. Per pole, `unite_route.capture` (256-token window), `direct_A`, c and c_wrong. The bank `e3/<pole>.npz` holds: the per-context top-200 by signed A (idx, A, a, c, c_wrong), U, A_U as fp16 [50, \|U\|] with a row scale, the SPEC4 B_t flag per U column, a_P, and the token strings. Gates: marked token, A = a⊙c (1e-5; failing input c from layer l+1), known number (failing input: reversed rank order), completeness. metrics.json is rewritten after every pole; samples/e3.jsonl holds the 5 sample poles. `jobs/instruments_dryrun_e3.py` and `steps/instruments_e3.json` (pipeline step).
- `scripts/driver_partition.py`: V (masked and unmasked), K, own ARI/AMI (selfcheck: 6 known ARI values, 3 known AMI values, MI by hand; sklearn on 600 random pairs: max diff ARI 0.0, AMI 3.5e-14), the 2,000-draw null, the ceiling, held-out, silhouette k, flags, echo-removed. Writes partitions.json and fills samples. `scripts/verdict_e3.py`: 5 gates, each with `--failing-input`; R1, R2, the detector; exits 0/4/5/1/3; verdict_e3.json and GRID_e3.md. `scripts/verdict_e3_r3.py` is a stub (exit 5 when its input is absent). `scripts/figures_e3.py` draws panels a, b, d. `scripts/dryrun_fabricate_e3.py` writes planted banks under `dryrun/` only.
- Estimate: 4.23 M tokens forwarded, 1.74 M full-depth equivalent. At sameweights' 16.2k tok/s (g6e.2xlarge, its own layer mix) the forwards take about 1 min. Per-pole attribution, top-k and npz writes add about 3–6 min, download and load about 4 min. Wall time is about 15 min (≈ 0.25 GPU-h, ≈ $0.6) against the §5.2 budget of 90 min. The bank is about 1 MB per pole.

## Dry run, printed lines verbatim
`instruments_dryrun_e3 --out studies/instruments/results/e3/dryrun/job` (tiny OLMo 3, CPU):
```
normal run: {"known_number": {"median_overlap": 1.0, "min_overlap": 1.0, "failing_input_median_overlap": 0.65, "pass": true, "failing_input_failed": true}, "ac": {"max_rel": 1.4137518178358732e-07, "failing_input_min_of_max_rel": 2.061931610107422, "n_contexts": 800, "tol": 1e-05, "pass": true, "failing_input_failed": true}, "layer5_calls": 0, "checks": {"A_U_vs_second_capture": 0.0002336423722116621, "top200_jaccard_min": 1.0, "ac_banked": 1.4137518178358732e-07, "aP_vs_reference_median": 0.0}, "n_U_median": 536.0, "n_U_in_B_total": 12, "samples": 5}
failing input: {"gate": "known_number", "message": "known number failed: median overlap 0.0", "recorded": {"median_overlap": 0.0, "line": 0.9, "pass": false}}
failing input: {"gate": "marked token", "message": "('L01N41-', \"the marked token differs from the items'\")"}
failing input: {"gate": "A = a * c", "c from layer l + 1": {"max_rel": 2.4534718990325928, "tol": 1e-05, "pass": false}, "c as built": 1.0343494949438536e-07}
failing input: {"gate": "completeness", "non_finite": {"L01N41+": ["non-finite"]}, "missing": ["L01N41+"]}
INSTRUMENTS_DRYRUN_E3_OK studies/instruments/results/e3/dryrun/job
```
Offline chain on that bank: `GATE partition sanity: 0 bad of 15 poles x 2 variants; ... -> pass`, `RULE R1: +0.003 [-0.025, +0.015] (n 15) -> not separated`, exit 0; the R3 stub exits 5. On the fabricated banks (`dryrun/fab_<plant>`):
```
input: RULE R1: +0.998 [+0.993, +1.008] (n 59) -> H_input holds | RULE R2: +0.700 [+0.700, +0.800] (n 59) -> H_predict holds | unmasked: D_ari +0.131 [+0.060, +0.985]
token: RULE R1: -1.001 [-1.005, -0.999] (n 59) -> H_token holds | RULE R2: -0.700 [-0.800, -0.700] (n 59) -> H_predict refuted
none:  RULE R1: -0.007 [-0.016, -0.005] (n 59) -> H_token holds | RULE R2: +0.000 [-0.100, +0.000] (n 59) -> not separated | H_boring: share above null 0.034 -> not refuted
FAILING_INPUT known: gate known_number failed, as it must; exit 3
FAILING_INPUT ac: gate ac failed, as it must; exit 4       (banked top-200 max rel 5.00e-01)
FAILING_INPUT sanity: gate sanity failed, as it must; exit 4   (118 bad of 59 poles x 2 variants)
FAILING_INPUT ceiling: gate ceiling failed, as it must; exit 4 (median ARI(s0, s1) -0.007 vs null p95 0.053)
FAILING_INPUT samples: gate samples failed, as it must; exit 4
BANK_INCOMPLETE: status done; 1 of 60 poles without a bank or a partition, e.g. ['L01N1006+']   -> exit 5
BROKEN: the failing input known passed gate known_number   -> exit 1 (metrics whose reversed-order overlaps equal the overlaps)
```

## Paths found
- B_t (SPEC4, T_15, 3,412 members, cut 0.2407): `studies/reuse/results/birth/1/t15/high_background.json`. It is the V mask and the flag.
- D′(J) at T_15: SPEC4's sets are only on S3 (`s3://pg-lineage-769063704696/results/reuse/birth/1/t15/falls/<pole>__c<c>.npz`, not fetched: no API call). The gate uses SPEC10's local bank instead: `studies/reuse/results/sharedinputs/1/t15/falls/<pole>__c<c>__own.npz` (own_direct_m50, 64 primary cases on 29 poles). Exclusion is that load's B_t (`.../sharedinputs/1/t15/high_background.json`; it shares 3,406 of 3,412 members with SPEC4's). For all 64 cases, D′(J) equals the first 50 of the banked unexcluded top-200 outside that B_t. All J contexts lie in the pole's T_15 top 50 and equal primary_items' capped J_ranks (asserted).

## Deviations
1. Layer-0 poles are dropped (no upstream MLP neuron). The "0–3" band is therefore layers 1–3.
2. Poles whose C has a single cluster (L01N2204-, L03N1140+) are excluded from every rule and listed.
3. Known number: SPEC10's sets replace SPEC4's (see above). The 20 poles are at linspace indices; the gate is the median over the 20 ≥ 0.9, with the minimum and the count below 0.9 recorded.
4. Drivers are the 200 largest *signed* A (top_m's convention). A_U is stored as fp16 divided by each row's max \|A[:,U]\|, with the scale in fp32. Raw fp16 left A ≈ 1e-6 in the subnormal range: the dry-run error was 1.7e-3 before this change and 2.3e-4 after. Token strings are banked JSON-encoded, because a numpy str array drops a trailing NUL (the dry run hit one).
5. Partition sanity uses the *mean* of ARI(V, random) per pole, within ±0.05. The median is not centered at 0: it sits near −0.06 for a V with one large cluster plus singletons, on a correct pipeline (205 of 351 real C-size configurations fall outside ±0.05). The brief's null-median clause is kept as the median over poles of the null median. The failing input is V against V in reversed rank order.
6. Echo-removed restricts V, K and C to non-echo contexts; V is not refit. The ceiling gate reads the 96 low-layer-bank poles; the all-pole ceiling is reported beside it. A failed ceiling cancels R1 only (§5.3).
7. `infra/aws_pg/bake/pip-freeze.txt` does not exist. The job imports only numpy, torch, transformers (via neurons_harvest) and repo modules, as reuse_lowlayer does.

## Open questions
1. **R1's H_token branch fires on a null bank.** With V and K both independent of C (fab_none), D = −0.007 [−0.016, −0.005] reads "H_token holds". The ARI median is biased negative for skewed partitions. A margin (H_token only below −0.05) or reading D against its null would fix this. This is the coordinator's decision before freeze 1.
2. The detector's clause k_silhouette ≥ 2 cannot fail when k ranges over 2..8, so the flag reduces to "ARI above the null p95". An exploratory flag (largest silhouette ≥ 0.25) is reported beside it.
3. R2's per-pole D is a multiple of 0.1, so the median's interval is coarse. The mean is reported beside it (E0 amendment 2 precedent). H_boring is read on the point share > 0.15 (§5.4); the interval is reported.
4. In the tiny dry run, the known number's failing input still overlaps 0.65 (top 50 of ≤ 1,024 columns). On Olmo it should fall far lower; a high value there would mean D′(J) barely depends on which contexts are summed.

## 2026-11-03 22:16Z: offline scripts brought to amendments 23 to 27 (builder-E3, after merging main at f676b7a67; job and items unchanged)
What changed. `verdict_e3.py`: R1's H_token line is −0.05 (am. 23), AMI's D read on the same lines beside it; R2 reads the mean over poles with the median beside it (am. 25); both side readings are cancelled with their rule. The detector flag is "best silhouette over k = 2..8 above its column-shuffle null's p95 and ARI(V, C) above its permutation null's p95", with each clause's share and the exploratory "silhouette ≥ 0.25" flag beside it (am. 24). The bands are named layers 1-3 and 4-31 everywhere (am. 26). The known-number gate follows am. 27; see below. `driver_partition.py`: the silhouette null uses 200 permutations, each column shuffled independently across contexts (`default_rng(0).permuted(X, axis=0)`), on both variants. `silhouette()` is now in numpy; the selfcheck asserts it equals sklearn's `silhouette_score` on 100 random cases. The selfcheck also asserts that a planted 3-direction matrix beats its null, and that at most 5 of 20 noise matrices do. `figures_e3.py`: panel a states R1's lines; panel b draws means; panel d names the low band and the flag. `dryrun_fabricate_e3.py`: the 20 known cases are now real reads of the fabricated A (keyed by pole: J, D′(J), the job's overlap and its reversed-order read). They draw nothing from the rng, and the 180 banks are array-for-array equal to the earlier ones.

Amendment 27, what is available. The job banked no different-pole read. The verdict computes one from the banked A_U (A on U, fp16 times the row scale). For known case i it takes the pole Q of case i + 1 (cyclic), sums Q's A_U over Q's J ranks, takes the top 50 with SPEC10's load's B_t excluded, and compares that set with case i's banked D′(J). This is a different pole's attribution at that pole's contexts. P's attribution at Q's contexts was never computed, so it cannot be read. The same route on each pole's own J is the positive control: it must reach 0.9 before the different-pole input counts, and it is reported against the job's exact overlaps. The reversed-order read stays the failing input while its median is below 0.9. At 0.9 or above it is printed as a FINDING and the different-pole input takes its place. **Under the frozen job, this branch cannot give a complete bank.** `instruments_e3.py` line 249 asserts that the reversed-order input fails, right after the 20 known poles. If on Olmo it does not fail, the job stops with status not done and 20 poles banked. The verdict then prints BANK_INCOMPLETE, reads the known-number gate from the 20 banked poles, writes `known_number_e3.json` and exits 5. Reading R1 and R2 would need a relaunch whose job does not assert on the reversed-order input; that is the coordinator's decision.

Printed lines, verbatim. `driver_partition.py --selfcheck`:
```
SELFCHECK {"known": "6 known ARI values and 3 known AMI values (sklearn's documented examples, 8/33 by hand), MI by hand", "sklearn_max_abs_diff": {"ari": 0.0, "ami": 3.547162563677375e-14}, "n_random_pairs": 600, "vectorized_permutations": "equal to the scalar ones", "clustering": "3 planted directions recovered with ARI 1", "silhouette_sklearn_max_abs_diff": 0.0, "silhouette_null": {"planted_3_directions_best": 0.9328670408455254, "its_null_p95": 0.4756837866426, "share_of_20_noise_matrices_above_their_null_p95": 0.0}}
```
Fabricated banks (`dryrun/fab_<plant>`, 59 included poles each):
```
input: GATE known number: median overlap 1.000 fed (job's 1.000, min 1.000, line 0.9, 20 cases); failing input: the contexts in reversed rank order (the job's read), median 0.570 -> pass
input:   known number reads: reversed order 0.570; different pole (A_U) 0.000; own J from A_U 1.000 (max |diff| vs job 0.020)
input: RULE R1: +0.998 [+0.993, +1.008] (n 59) -> H_input holds | AMI beside it: +1.002 [+0.988, +1.017] (n 59) -> H_input holds
input: RULE R2 (mean): +0.732 [+0.688, +0.776] (n 59) -> H_predict holds | median beside it: +0.700 [+0.700, +0.800] (n 59) -> H_predict holds
input: H_boring: share above null 1.000 (line 0.15) -> H_boring refuted
input: DETECTOR flagged share: layers 1-3 +1.000 [+1.000, +1.000] (n 29); layers 4-31 +1.000 [+1.000, +1.000] (n 30)
token: RULE R1: -1.001 [-1.005, -0.999] (n 59) -> H_token holds | AMI beside it: -1.001 [-1.005, -0.995] (n 59) -> H_token holds
token: RULE R2 (mean): -0.703 [-0.749, -0.658] (n 59) -> H_predict refuted | median beside it: -0.700 [-0.800, -0.700] (n 59) -> H_predict refuted
token: DETECTOR flagged share: layers 1-3 +0.000 [+0.000, +0.000] (n 29); layers 4-31 +0.000 [+0.000, +0.000] (n 30)
token:   silhouette above its null: layers 1-3 0.138; layers 4-31 0.000 | exploratory flag (silhouette >= 0.25): layers 1-3 +0.000 [+0.000, +0.000] (n 29); layers 4-31 +0.000 [+0.000, +0.000] (n 30)
none:  RULE R1: -0.007 [-0.016, -0.005] (n 59) -> not separated | AMI beside it: -0.014 [-0.028, -0.004] (n 59) -> not separated
none:  RULE R2 (mean): -0.015 [-0.054, +0.027] (n 59) -> not separated | median beside it: +0.000 [-0.100, +0.000] (n 59) -> not separated
none:  H_boring: share above null 0.034 (line 0.15) -> H_boring not refuted
none:    silhouette above its null: layers 1-3 0.069; layers 4-31 0.033 | exploratory flag (silhouette >= 0.25): layers 1-3 +0.000 [+0.000, +0.000] (n 29); layers 4-31 +0.000 [+0.000, +0.000] (n 30)
FAILING_INPUT known: gate known_number failed, as it must; exit 3
FAILING_INPUT ac: gate ac failed, as it must; exit 4
FAILING_INPUT sanity: gate sanity failed, as it must; exit 4
FAILING_INPUT ceiling: gate ceiling failed, as it must; exit 4
FAILING_INPUT samples: gate samples failed, as it must; exit 4
```
Amendment 27 on copies of `fab_input`, made by a scratch script that is not committed. `fab_input_revhigh`: every reversed-order overlap set equal to its overlap. `fab_input_revhigh_stopped`: the same, with only the 20 known poles banked and status `running`, which is the frozen job's state after its assert. `fab_input_shared`: every known pole's npz and case replaced by the first known pole's, so the different-pole read reproduces D′(J). `fab_input_posctrl`: each case's D′(J) replaced by the next case's, on the revhigh bank.
```
revhigh:  GATE known number: median overlap 1.000 fed (job's 1.000, min 1.000, line 0.9, 20 cases); failing input: the contexts of a different pole (amendment 27), median 0.000 -> pass
revhigh:    known number reads: reversed order 1.000 (FINDING: the reversed-rank-order contexts reproduce D'(J) at median overlap 1.000 (amendment 27): D'(J) depends little on which of the pole's contexts are summed); different pole (A_U) 0.000; own J from A_U 1.000 (max |diff| vs job 0.020)
revhigh:  exit 0;  --failing-input known: FAILING_INPUT known: gate known_number failed, as it must; exit 3
stopped:  BANK_INCOMPLETE: status running; 40 of 60 poles without a bank or a partition, e.g. ['L03N1000+', 'L02N1001-', 'L02N1002+']
stopped:  GATE known number: median overlap 1.000 fed (job's 1.000, min 1.000, line 0.9, 20 cases); failing input: the contexts of a different pole (amendment 27), median 0.000 -> pass
stopped:  KNOWN_NUMBER_E3 studies/instruments/results/e3/dryrun/fab_input_revhigh_stopped/out/known_number_e3.json   -> exit 5
shared:   GATE known number: median overlap 1.000 fed (job's 1.000, min 1.000, line 0.9, 20 cases); failing input: the contexts of a different pole (amendment 27), median 1.000 -> FAIL   -> exit 3
shared:   --failing-input known: BROKEN: the failing input known passed gate known_number   -> exit 1
posctrl:  GATE known number: median overlap 1.000 fed (job's 1.000, min 1.000, line 0.9, 20 cases); failing input: the contexts of a different pole (amendment 27), median 1.000 -> FAIL
posctrl:    known number reads: reversed order 1.000 (FINDING: the reversed-rank-order contexts reproduce D'(J) at median overlap 1.000 (amendment 27): D'(J) depends little on which of the pole's contexts are summed); different pole (A_U) 1.000; own J from A_U 0.000 (max |diff| vs job 1.000)   -> exit 3
```
Tiny-model job bank (`dryrun/job`, 15 included poles, a real capture): `GATE known number: median overlap 1.000 fed (job's 1.000, min 1.000, line 0.9, 4 cases); failing input: the contexts in reversed rank order (the job's read), median 0.650 -> pass`; `known number reads: reversed order 0.650; different pole (A_U) 0.000; own J from A_U 1.000 (max |diff| vs job 0.000)`; `RULE R1: +0.003 [-0.025, +0.015] (n 15) -> not separated`; `RULE R2 (mean): -0.013 [-0.100, +0.073] (n 15) -> not separated`; `silhouette above its null: layers 1-3 1.000; layers 4-31 1.000`; exit 0.

Run time, measured on the laptop. `driver_partition.py` (selfcheck about 5 s included) took 27.7, 28.6 and 28.9 s on the three 60-pole fabricated banks (|U| = 400) and 11.2 s on the 16-pole job bank. `verdict_e3.py` took 0.2 s. `pole_record` on synthetic poles took 0.92 s per pole at |U| = 5,000 and 1.53 s at |U| = 10,000, the 50 × 200 upper bound. That puts 353 poles at 5.4 to 9.0 min, under the 30-minute line, so the silhouette null keeps 200 permutations.

Open question for the coordinator (amendment 24's clause may have no room to fail on real A). On the tiny model's real capture, every included pole's best silhouette exceeds its column-shuffle null's p95: 15 of 15, median 0.312 against a median p95 of 0.126, while ARI(V, C) is at its null there. On the iid fabricated banks the clause fires at about its nominal rate (0.034 to 0.069, 0.138 in one band of 29). Shuffling each column independently also removes per-context scale and correlation between columns. Real A rows carry both, so the clause may fire on every Olmo pole, and the flag would again reduce to the ARI clause. Each clause's share by band is printed so the reduction will be visible. The rule is implemented as amended.
