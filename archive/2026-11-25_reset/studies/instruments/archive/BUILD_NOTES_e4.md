# BUILD_NOTES_e4 (builder-E4, branch research/inst-e4, 2026-11-03; EXPLORATORY stage, amendment 40)

## What was built
- `scripts/driver_partition.py --linkage {average,ward}` (default average, unchanged). Ward: masked A_U rows, L2-normalized, `linkage(Xn, "ward")`, k = |C|, held-out refit with Ward. Writes `results/e3/partitions_ward.json`. It asserts equality with the reader on every included pole. The reader's JSON holds no labels, so the check runs the reader's own `ward_cut` (source read from `recount_e3.py`) on the same rows and compares labels element for element; it also compares the JSON's ari_WC, ari_WK, ari_WDoc, largest_W_share and ho0_ward to 1e-12. Printed: `WARD_READER_CHECK {"n_included": 351, "n_labels_equal": 351, "max_abs_diff_banked_numbers": 1.1102230246251565e-16, "pass": true}`, median ARI(W, C) 0.4415. Failing input (scratch check): the average-linkage V in place of W leaves 5 of 351 equal, so the check fails.
- `scripts/build_items_e4.py` → `inputs/e4_items.json` (sha256 60d6279b8ae2…). 277 cases on 234 neurons: layers 1–3 have 86, layers 4–31 have 191. 74 poles have fewer than two qualifying clusters. Side A has median 12 contexts; side B has median 10 (range 6–12). There are 5,855 captures. 20 known cases. 3 sample cases: L10N9100-, L16N5767-, L24N8193+.
- `infra/aws_pg/jobs/instruments_e4.py`. One T_15 load. The parent's activation and completeness gates run first. Then ā and B_t, with B_t asserted equal to E1's banked set before any case. Per case: capture A and B; D′(A) and D′(B), top 50 with B_t excluded; s_true; the s4 proxy giving s_proxy and the proxy overlaps (plus a reported |ā| variant). Read on A: identity, identity_fail, own, cross and random under zero and under mean, other__zero, and four planted arms. Banked in `e4/<pole>.npz`; `metrics.json` is rewritten after every case; `samples/e4.jsonl`. Also `jobs/instruments_dryrun_e4.py` and `steps/instruments_e4.json`.
- `scripts/verdict_e4.py`. 9 gates, each with `--failing-input`. R1 and R2 as §6. Reported numbers as the brief lists them. Exits 0/4/5/1/3. Writes `verdict_e4.json` and `GRID_e4.md`. Every printed line starts with EXPLORATORY.
- `scripts/figures_e4.py` → `fig_e4.png` and `.svg`. Panel a: I_zero against s_proxy. Panel b: I_zero against s_true. Each panel shows the program's line, the median-I null, and the new fit with its 95% band over neurons.

## Dry run, printed lines verbatim (full stdout: `results/e4/dryrun/dryrun_e4_stdout.txt`)
```
real inputs: {"cases": 277, "neurons": 234, "by_band": {"deep": 191, "low": 86}, "known": 20, "captures": 5855, "readouts": 3433, "forwards_A": 40046, "capture_tokens": 1400538, "readout_tokens": 9563379, "rate_tok_s": 15904.63532340687, "units_min": 11.489226020232804, "fixed_min": 5.346354100060855, "wall_min": 16.835580120293663, "gpu_h": 0.28059300200489434, "dollars": 0.6173046044107676, "known_reversed_median": 0.33999999999999997}
tiny run: {"gates": {"B_t": {"value": 0, "pass": true, "failing_input_failed": true}, "known_number": {"pass": true, "failing_input_failed": true}, "identity": {"value": 0.0, "pass": true, "failing_input_failed": true}, "exclusion": {"value": 0, "pass": true, "failing_input_failed": true}, "own_room": {"value": 0.8891148175777929, "pass": true, "failing_input_failed": false}, "planted": {"value": 1.0, "pass": true, "failing_input_failed": true}, "samples": {"pass": true}}, "checks": {"own_overlap_min": 0.98, "proxy_overlap_min": 1.0, "aP_vs_reference_median": 0.0}, ...}
job failing input: {"gate": "B_t", "message": "B_t recomputed from this load's ā differs from E1's banked B_t: 2 members"}
job failing input: {"gate": "known_number", "message": "known number failed: median overlap 0.14"}
job failing input: {"gate": "marked token", "message": "('L04N70+', 'A', \"the marked token differs from the items'\")"}
verdict on the tiny bank: exit 1 - a failing input did not fail: ['own_room']
  fab_fit: EXPLORATORY RULE R1 r(I_zero, s_proxy) 0.9393 [0.9204, 0.9548] n 120 -> EXPLORATORY: the forecast holds
  fab_fit: EXPLORATORY RULE R2 I_zero = 0.0750 [0.0661, 0.0849] + 1.4476 [1.4152, 1.4777] s_true -> EXPLORATORY: the program's fit generalizes
  fab_none: EXPLORATORY RULE R1 r(I_zero, s_proxy) -0.0491 [-0.2092, 0.1169] n 120 -> EXPLORATORY: not separated
  fab_negative: EXPLORATORY RULE R1 r(I_zero, s_proxy) -0.9399 [-0.9555, -0.9207] n 120 -> EXPLORATORY: refuted
  verdict failing input: EXPLORATORY FAILING_INPUT known_reversed: gate known_number failed, as it must; rules cancelled (exit 3)
  (activation_wrong, completeness_wrong_layer: exit 3; bt_spec4, identity_one, exclusion_unexcluded, own_other, planted_same_layer, samples_missing: exit 4)
  incomplete bank: EXPLORATORY E4_BANK_INCOMPLETE: the E4 bank lacks what the spec names; nothing is computed or written. (exit 5)
  broken gate: EXPLORATORY a failing input did not fail: ['own_room'] (exit 1)
INSTRUMENTS_DRYRUN_E4_OK
```
On the tiny bank (6 layers, width 128) the room gate's other-pole input falls 0.455: on a tiny model every upstream neuron feeds every pole. E1b's real-model value for "a different pole's sets" was 0.003. A failure on Olmo would exit 1 and be read, not patched.

## Size and time
Forwards: 5,855 captures plus 3,433 readouts on side A (40,046 context forwards). This is an upper bound: it counts the planted arms on every case above layer 7. That is 10.96 M tokens. At E1's measured 15,905 tok/s on an L40S the forwards take 11.5 min; E1's download, load, known and background add 5.3 min. Total ≈ 16.8 min ≈ **0.28 GPU-h (≈ $0.62)** against the 0.4 GPU-h budget. Recommended pg budget: 60 min.

## Deviations
1. 277 cases, not the 100–200 the spec expected. The Ward partition is balanced, so 277 of 351 poles have two qualifying clusters.
2. s_proxy, the primary: s4's definition with mean_x |a_k(x)| and mean s_l over the side's own contexts; the 0.64 known number refers to this form. (cg, cu) are each side's own mean coefficients, following amendment 40's "over the side". s4 used J's coefficients for both sides. Amendment 40 also names "the banked T_15 ā". I read that as the |ā| variant and report it as s_proxy_abar; it decides nothing.
3. Known cases: only 16 of E3's 20 known poles are E4 cases. So the 20 are drawn from the 38 E4 cases on SPEC10 T_15 poles, at linspace indices in (layer, pole) order. D′_bank sums the E3 bank's A_U over A's ranks, with E1's B_t excluded. A_U is A on the union of the per-context top-200 lists; E3's verdict showed this route reproduces SPEC10's D′(J) at 1.000. The reversed-rank bank sets overlap D′_bank at a median of 0.34. The job asserts the known number; its failing input is recorded, and the verdict exits 1 if it does not fail.
4. B_t: the items carry E1's banked members. The job recomputes B_t and asserts equality. SPEC4's set, which differs in 6 members, is the registered failing input.
5. Added arms: identity_fail (the identity gate's failing input) and other__zero (the room gate's). other__zero uses the D′(A) of the most recent earlier case on another neuron with layer ≤ L, so the set is upstream of the pole; the first case has none. Planted gate as in E1: the largest-|ā| B_t member of B's unexcluded top 50, on cases that have one.
6. A is the larger qualifying cluster (ties go to the smaller first rank); reads are on A only, one direction per case, as in the brief.

## Open questions
1. **Which s_proxy is primary:** per-side mean |a| (s4, as built) or |ā|? Decide before `instruments-freeze-4x`.
2. **95 of 277 cases have sides A and B that share a document.** The brief applies the document rule within a side; amendment 40's "in separate documents" could also be read across sides. The verdict reports R1 on the 182 cases with no shared document beside the primary.
3. Launch (no launch made): upload `inputs/e4_items.json` to `s3://pg-lineage-769063704696/results/instruments/e4/inputs/e4_items.json` and `steps/instruments_e4.json` to `s3://pg-lineage-769063704696/results/instruments/e4/1/steps.json`. Then run `./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/instruments/e4/1/steps.json" --type g6e.2xlarge,g6e.4xlarge,g6e.xlarge --no-weights --s3-prefix results/instruments/e4/1 --budget-min 60 --json --detach`. Afterwards: `uv run --no-project --with numpy python studies/instruments/scripts/verdict_e4.py --run studies/instruments/results/e4/1/t15`.
