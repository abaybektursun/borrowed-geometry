# SPEC11 (sharedbirth): different-model read, 2026-11-03 (Opus 5.5)

The frozen outcome reproduces: Y1f (fresh, deciding) is −0.014 [−0.076, 0.025] at seed 2, and its upper end is at most 0.034 at every seed from 0 to 9, so H_old-at-birth is refuted on the frozen rule; Y1 reads the same on the primary set (−0.005 [−0.054, 0.028]). The write-up cannot be closed as written: 24 corrections are listed in §G. Four of them change what a sentence claims:

- "Symmetric" fails the paired test on the fresh set. The reverse ratio minus I_K is 0.025 [0.011, 0.089]. 62 of the 101 reverse readouts are, bitwise, other cases' cross_K readouts re-paired, so the agreement of the medians is partly by construction.
- "K's own fall 0.544, as J's 0.544" is the same readouts counted twice. 62 of the 101 K-own readouts are, bitwise, other cases' own′ readouts. The two pooled medians are equal to every digit.
- "Not a comparison against established clusters" leaves out the 18 K that are only an older cluster. 39 of the 101 K reads are older than J, and on them d is −0.030 [−0.073, 0.017] (exploratory). The qualifier "mostly born together" describes the K list but does not change the reading.
- After adjusting for the overlap, the fresh d is 0.062 [0.020, 0.090] (exploratory), against −0.005 [−0.023, 0.022] on the primary set. "One line for the older cluster and the others alike" and "no preference" hold for the raw ratio and the primary set. They do not hold per shared driver on the deciding set.

## 0. Scope and scripts

The bank `sharedbirth/1/t07` to `t13` (693 files) was read only, together with `inputs/birth_items.json`, SPEC4's `results/birth/verdict_birth.json` and SPEC4's birth-load falls `results/birth/1/t??/falls/`. Every script is in this directory. None shares code with `scripts/verdict_sharedbirth.py` or `scripts/review/fable_sharedbirth_recount.py`.

- `recount_reader.py <seed>` rebuilds the case list from the items, SPEC4's live flags, SPEC10's K rule and §2's existence rule. It computes every fall from the npz, I_O, I_K, d, the cancel rule, K's own fall, the reverse arm, the sibling split, the K-own-fall ≥ 0.25 reading, the rules, and the known number against SPEC4's falls. Outputs: `recount_reader_seed{0,1,2}.json`.
- `samples_reader.py` checks every row of `samples/arms.jsonl` on all seven loads against its npz. Output: `samples_reader.json`.
- `gates_reader.py` rebuilds B_t from `abar.npz` and checks every banked set and the exclusion's failing input. Output: `gates_reader.json`.
- `explore_reader.py` covers the K kinds, the line, the overlap-adjusted d, symmetry, re-paired readouts, the two-K null, per load, per neuron, the rule's room and the seeds. Output: `explore_reader.json`.
- `rerun/`: the frozen verdict rerun with `--out` here, and the five failing inputs with their exit codes.

I ran no git command and made no AWS call.

## A. Recount against the verdict

My code at seed 0 reproduces every verdict number and interval to the last printed digit (`recount_reader_seed0.json`). The rerun of the frozen verdict into `rerun/` produces a `verdict_sharedbirth.json` whose `count`, `gates`, `rules`, `reported`, `predictions` and `cases` equal the committed file (`rerun/verdict_rerun.log`, exit 0).

1. **Case list.** Rebuilt from the words of SPEC10 §3/§5 and SPEC11 §2: 107 SPEC10 cases, 83 listed, 101 K kept, 34 K dropped, 24 cases left without a K. Births by load T_7 to T_13 are 3, 4, 4, 10, 8, 24, 30. The list equals every load's `cases.json` case for case (`recount_reader_seed2.json → summary.list_equal_bank` true).
2. **Falls.** Every fall recomputed from its npz equals `metrics.json` (largest difference 0.0). Every arm read on J has the same a_before on the same contexts (largest difference 0.0). Every reverse arm ablates D′(J), and every K-own arm ablates the crossK set.

| quantity | verdict, seed 0 | recount, seed 1 (`recount_fable.txt`) | this read, seed 2 |
|---|---|---|---|
| listed; live; cancelled (primary — fresh) | 47; 47; 0 — 36; 36; 0 | same | 47; 47; 0 — 36; 36; 0 (swapped: 47 and 36 cancelled) |
| own′, cross_O, random′, identity medians, primary | 0.545, 0.089, 0.003, 0.000 | own′ 0.545 | 0.545, 0.089, 0.003, 0.000 (identity largest abs 0.0) |
| same, fresh | 0.541, 0.106, −0.000, 0.000 | own′ 0.541 | 0.541, 0.106, −0.0002, 0.000 |
| I_O primary; fresh | 0.171 [0.084, 0.284]; 0.218 [0.146, 0.376] | 0.171 [0.084, 0.290]; 0.218 [0.146, 0.376] | 0.171 [0.084, 0.284]; 0.218 [0.146, 0.370] |
| I_K primary; fresh | 0.215 [0.089, 0.276]; 0.247 [0.081, 0.398] | 0.215 [0.092, 0.277]; 0.247 [0.081, 0.396] | 0.215 [0.089, 0.288]; 0.247 [0.081, 0.396] |
| **Y1**, d primary | −0.005 [−0.051, 0.028], H_old-at-birth refuted | −0.005 [−0.053, 0.028] | −0.005 [−0.054, 0.028], H_old-at-birth refuted |
| **Y1f**, d fresh | −0.014 [−0.076, 0.025], H_old-at-birth refuted | −0.014 [−0.076, 0.026] | −0.014 [−0.076, 0.025], H_old-at-birth refuted |
| pooled d | −0.013 [−0.048, 0.023] | – | −0.013 [−0.048, 0.023] |
| share I_O > I_K | 0.468 [0.318, 0.625]; 0.417 [0.303, 0.529] | 0.47; 0.42 | 0.468 [0.311, 0.620]; 0.417 [0.303, 0.529] |
| K's own fall per case; per K; K under 0.25 | 0.534 [0.465, 0.607]; 0.531; 0 — 0.555 [0.414, 0.643]; 0.554; 1 | 0.534; 0.555 | same points; [0.465, 0.607] and [0.414, 0.645] |
| d, K own fall ≥ 0.25 only | −0.005 [−0.051, 0.028] (47; 56) — −0.014 [−0.078, 0.042] (35; 44) | [−0.053, 0.028]; [−0.078, 0.034] | [−0.054, 0.028] (47; 56) — [−0.078, 0.042] (35; 44) |
| reverse fall; its ratio to K's own fall | 0.090; 0.206 [0.064, 0.265] — 0.104; 0.242 [0.101, 0.489] | 0.090; 0.104 | 0.090; 0.206 [0.068, 0.271] — 0.104; 0.242 [0.101, 0.489] |
| d over sibling K | −0.011 [−0.072, 0.088] (32; 35) — −0.014 [−0.078, 0.007] (33; 38) | – | −0.011 [−0.072, 0.088] (32 on 19 neurons) — −0.014 [−0.078, 0.017] (33 on 16) |
| d over non-sibling K | −0.005 [−0.030, 0.026] (15; 21) — 0.085 [−0.118, 0.456] (5; 7) | – | same (15 on 12 neurons; 5 on 4) |
| SPEC4's per-case I, same cases; median abs diff to I_O; largest | 0.163; 0.004 — 0.219; 0.004 | – | 0.163 [0.105, 0.285]; 0.0044; 0.040 — 0.219; 0.0042; 0.028 |
| known number vs SPEC4's falls (own′, cross_O; 47 primary) | median 0.00142; next case 0.0805 | not computed (see F7) | median 0.00142, largest 0.023; next case 0.0805; SPEC4's I recomputed from its npz equals `verdict_birth.json` (diff 0.0) |
| same, fresh cases (not a gate) | – | – | median 0.0024 over the 36 fresh cases, which also have SPEC4 npz |

3. **Seeds** (`explore_reader.json → seeds`). Y1's upper end is 0.0278 at every seed from 0 to 9. Y1f's upper end is 0.0254 at nine seeds and 0.0337 at seed 6. The reading does not depend on the seed.
4. **SPEC4's clean activations against this run's, same contexts and same load.** The largest absolute difference is 11.4, on an activation of 2,067 (`L25N5749+:c0`, T_8). The median per-case largest relative difference is 0.016. These are bf16 values on another card at a checkpoint where the pole reaches four digits, and the falls agree (0.0014). This is not a defect, but "the same instrument" should not be read as bitwise.

## B. Could each gate fail, and could the rule read the other way?

| gate | value | failing input | room? |
|---|---|---|---|
| known_number per load (median over three poles) | 0.00025 to 0.00133 | previous checkpoint 0.030 to 0.147, line 0.01 | Yes. Job records; not recomputable offline. Per-pole values reach 0.0027 at T_7 (`t07/metrics.json → known_number.per_pole`). |
| completeness per load | 0.00087 to 0.00128 | wrong layer 0.23 to 0.33 | Yes; job record. Identity value null (F4). |
| capture_identity per load | 0 on 20 contexts | layer L−1: 1.58 to 49.25 (≈ the pole's own magnitude, 1.57 to 49.26) | Yes; job record. |
| known_spec4 | 0.00142 (reproduced) | next case 0.0805 (reproduced) | Yes. |
| exclusion | 0 members in B_t over 552 sets; every ranked set is the first 50 outside B_t | 1,493 members in the unexcluded top-50s (reproduced per load: 135, 166, 88, 339, 145, 303, 317) | Yes. B_t equals the top 1% of abs(abar) at every load (symmetric difference 0; `gates_reader.json`). |
| positive_control primary; fresh | own′ 0.545; 0.541 against 0.25 | random′ 0.003; −0.000 | Yes. One-sided: no ceiling (F4). |
| cancel_share | 0; 0 | swapped 1.0; 1.0 | Yes. The case nearest to cancelling: `L06N10970-:c3`, own′ 0.361 against 2·abs(random′) 0.220; min n_pos 5. |
| k_validity | 0 | 30 cases with a dropped K put back | Yes, for the `later` check. The failing input runs the existence function on the rule's own list. It does not plant a later-born K in a banked `cases.json`, so the bank-against-rule comparison has no failing input of its own (F5). |

5. **Rule room** (`explore_reader.json → room`). To read "H_shared-at-birth refuted" (lower end above 0.05) at the observed spread, the median d would need to be about 0.099 on the primary set and 0.112 on the fresh. If I_K sat at SPEC4's two-neuron null (0.012), d would be 0.159 [0.072, 0.272] on the primary and 0.206 [0.134, 0.358] on the fresh. Both sets would then read H_shared-at-birth refuted, so the rule could fire the other way.
   - Observed: 15 of 47 primary and 12 of 36 fresh cases have d above 0.05. So do 8 of 28 and 4 of 17 neurons' medians.
   - 1.2% and 0.9% of bootstrap draws have a median d above 0.05.
6. **Leave one neuron out.** On the fresh set the upper end stays at or under 0.042 whichever neuron is dropped. On the primary set it is at most 0.0498 (dropping `L12N5641`). No single neuron carries Y1f.
7. **What the rule does not test.** H_shared-at-birth ("the two are the same") has no lower line. "Below 0.05" refutes H_old-at-birth but does not establish equality: the fresh interval reaches −0.076, larger in size than the line on the other side. The verdict's outcome string "(at the birth the dependence is shared)" states more than the rule tests (F3).
8. **Failing inputs.** Each of the five logs in `failing/` names only its targets as failed:
   - `known_next_case` fails `known_spec4` (0.0805);
   - `capture_wrong_layer` fails `capture_identity` at all seven loads (1.58 to 49.25);
   - `positive_random` fails both positive controls (0.0034; −0.0002);
   - `cancel_swapped` fails both cancel shares (1.0);
   - `k_born_later` fails `k_validity` (30).

   Rerun here, each exits 1 and its output equals the committed log line for line (`rerun/failing_*.log`; 0 differing lines after path stripping). The capture failing input is the job's banked number, so a broken hook in the job would not be caught offline.

## C. Samples

9. **Real text, marked token last.** All 552 rows of `samples/arms.jsonl` (18, 33, 24, 60, 57, 150, 210 per load; 5,440 contexts) were read. Every prompt ends with its marked token (5,440 of 5,440). Examples:
   - T_13 `L06N10970-:c3`, J's context ending "important reviews on ultra-violet" with ` iolet` marked: own′ 0.509, cross_O 0.131, cross_K 0.087, random′ 0.079.
   - The same case on K's context ending "a well-equipped greenhouse": K-own 0.906, reverse −0.019.
   - T_10 `L09N7823+:c5` on " air leakage": own′ 0.548, cross_O 0.065, cross_K 0.221, random′ 0.018; on K's " Membrane Potential": K-own 0.415, reverse 0.036 (`samples_reader.json → examples`).
10. **Scored quantity.** sign × silu(g) × u from the npz equals a_before to a relative 1.4e-7 on every load, so the scored value is the pole's sign-adjusted activation. The per-context fall is (a_before − a_after)/a_before.
11. **npz against samples.** Contexts, their order, a_before, a_after, the per-context fall and the job fall are equal (largest difference 0.0 on every load).
12. **K's contexts are not J's.** On all 101 K reads the K-own and reverse contexts are a different list, and none of their tokens is in J's list (largest shared count 0; `recount_reader_seed2.json → summary`).
13. **The write-up's named contexts.** ` dye` at T_7 (own′ 0.4469, a 725.6 → 401.4) is in `1/t07/samples/arms.jsonl`. `ox` at T_12 (−0.0357, a 1.826 → 1.891) is in `1/t12/samples/arms.jsonl`. They are not in `t13`, as RESULTS' parenthesis reads. "Scored right/wrong" here means a positive or negative fall. The T_7 known-number contexts are as REVIEW §0 states (0.1610 against 0.1610; −0.1603 against −0.1595).

## D. The prose against the bank

14. **(i) "62 of the 83 own-case K were born at the same load as J."** True (`explore_reader.json → K_kinds`).
    - 101 K reads: 62 born at J's load, 21 earlier (16 by one load, 2 by two, 2 by three, 1 by four), 18 only an older cluster.
    - By set: primary 30 / 13 / 13, fresh 32 / 8 / 5.
    - 48 of 83 cases have only same-load K; 35 have at least one older K.
    - The 18 only-O* K are older clusters by definition. 17 of them are the older cluster of a case born at or before t_b(J), and 14 are J's O*'s own O*. Their own births are not dated.
    - So "seldom reads a cluster older than J by more than one load" (Limits) and "not a comparison against long-established clusters" (POST) count only the dated K and leave out these 18.
15. **(ii) The line.** I = 0.0293 + 1.699 s over 184 reads (83 O*, 101 K), Pearson r 0.780, Spearman 0.80; with an older-cluster term, 0.0186 + 1.705 s + 0.0223. Both equal `explore_fable.json`.
    - The O* term with its interval: 0.022 [−0.006, 0.052] pooled, 0.001 [−0.024, 0.030] primary, 0.052 [−0.005, 0.113] fresh (`→ O_term_boot`).
    - 28 of 184 reads are below 0 and one is above 1. Without neuron `L14N5001`, r is 0.84.
16. **(iii) Adjusted d.** Defined as the case's O* residual from the pooled line minus the mean of its K residuals (equivalently d − 1.70·(s_JO − mean s_KJ)), the medians are −0.0048 primary and 0.0623 fresh, which reproduces the write-up.
    - With intervals (seed 2): −0.005 [−0.023, 0.022] and 0.062 [0.020, 0.090]. With the line refit in each draw: 0.064 [0.023, 0.094]. Pooled: 0.020 [−0.011, 0.052].
    - The fresh interval excludes 0, and its point lies above the 0.05 line. The write-up gives no interval, and REVIEW F2 calls it "slightly more". At T_15 the adjusted d was within ±0.02 on both sets (SPEC10 read), so the birth fresh set differs from T_15 here.
    - d tracks the overlap difference s_JO − mean s_KJ: Pearson 0.78 primary, 0.64 fresh. The fresh K share more with J than O* does (median s_JO − s_KJ −0.02).
17. **(iv) Sibling and non-sibling splits.** All numbers match (A). REVIEW F2's "the sibling split reads the same as the whole on both sets" is wrong for the primary set. Its interval [−0.072, 0.088] contains 0.05 and would read not separated.
18. **(v) "Symmetric".** The unpaired medians are close: reverse ratio 0.206 and 0.242 against I_K 0.215 and 0.247. Paired per case, reverse ratio minus I_K is:
    - primary −0.002 [−0.020, 0.016];
    - fresh 0.025 [0.011, 0.089], lower end 0.011 to 0.016 at seeds 0 to 9;
    - pooled 0.006 [−0.003, 0.021].

    The median absolute per-case difference is 0.053 and 0.090; Spearman 0.83 and 0.88. 62 of the 101 reverse readouts are, bitwise, another case's cross_K readout at the same load (`→ repaired_readouts`). For a same-load pair (A, B) the reverse ratio of A is I_K of B, so the two distributions share most of their members by construction. "Symmetric" holds on the primary set; on the fresh set the paired interval excludes 0.
19. **K's own fall "0.544, as J's 0.544".** The pooled median of K's own fall per case is 0.5442854413805344, and the pooled median own′ is the same number. 62 of 101 K-own readouts are another case's own′ readout (all 62 same-load K, none of the 39 older). The single fresh K under 0.25 (0.238) is likewise the own′ of `L18N2993+:c3`. This equality is not evidence that K is active "as J is". The 39 older K have their own readouts, with a median own fall of 0.534.
20. **(vi) The Decision's "about a fifth at the birth and about a quarter at the end".** The birth values are I_O 0.171 and 0.218 and I_K 0.215 and 0.247, a range of 0.17 to 0.25. The end-of-training values are 0.24 to 0.33 (SPEC10, SPEC4, SPEC6). "About a fifth" understates the fresh birth I_K (0.247). The numbers should be given. "In proportion to the drivers the two clusters share" reads as a line through 0. The fit has intercept 0.03 and r 0.78, and at s = 0 the median I is −0.000 (11 O* reads) and −0.015 (9 K reads). "Rising with" is the literal claim. "No preference" is stronger than "not larger by 0.05 (upper ends 0.025, 0.028)", and the fresh adjusted d leans the other way (item 16).
21. **(vii) Limits.**
    - Correct: seven loads, 3 to 30 births; 83 cases on 45 neurons; 73 of 101 siblings; fresh non-sibling 5 cases on 4 neurons; the two-K null 0.103 against 0.088; the primary set's re-read of SPEC4.
    - The two-K null is reproduced only with one definition: the median over the 18 two-K cases of the case's mean abs(I_O − I_K each). Over reads it is 0.079, and with abs(I_O − I_K) 0.058 (`→ two_K_null`).
    - Wrong as worded: "62 of the 83 own-case K ..., so the comparison seldom reads a cluster older than J by more than one load" (item 14).
    - Missing: the 62/101 re-paired K-own and reverse readouts (items 18 and 19), which SPEC10's Limits carried for its own bank (117 of 135).
    - Missing: the GPU row. The job wall of 0.371 h lies under its predicted interval [0.4, 1.2]; the billed 0.401 h lies inside. The row landed by its refuted-if column, which SPEC10's Result 54 would have said.
22. **(viii) Other numbers checked and correct.**
    - RESULTS header: 0.401 h, 0.371 h, 12,538 forwards, 4,664 captures, 4.38 M tokens, 693 local files.
    - Result 56: known numbers under 0.0014 against 0.03 to 0.15; capture 1.6 to 49; 1,493; 30; 0.545 and 0.541; identity on 829 contexts (sum of `identity_arm.n_contexts`); 0.534 and 0.555; 1 of 101; per case I diff median 0.004, largest 0.040.
    - Result 57: all rule and reported values.
    - Result 58(d): per-load medians run from −0.193 (fresh T_12, 6 cases) to 0.151 (primary T_11, 5 cases) on 3 to 18 cases per set and load.
    - Result 58(e): `L14N5001-` gives d −0.559 at T_12 and +0.456 at T_13, own′ 1.295 against cross_K 1.340. The same neuron also has the third-smallest d (−0.369, `:c1`).
    - README cost 10.397 = 9.996 + 0.401. The itemization sums to 10.395; the 0.002 gap predates SPEC11.
    - CLAIMS U56 and U57 numbers. NEXT item 10 numbers. JOURNAL numbers.
23. **Overstatements in the prose relative to the frozen rule and the bank.**
    - "equals" (RESULTS 57, I_O against SPEC4's I). The medians are 0.171 against 0.163.
    - "the same as I_K, so the dependence is symmetric" (RESULTS 57, REVIEW F2, POST, NEXT 10). See item 18.
    - "as J's lower J (0.544)" (RESULTS 58(a), POST, REVIEW F2). See item 19.
    - "along one line for the older cluster and the others alike" (RESULTS 58(b), CLAIMS U58, POST). See items 15 and 16.
    - "no preference for the cluster UNITE paired as the older one" (Decision, REVIEW §3). See item 20.
    - "at the birth the measured dependence is between clusters of one neuron born together" (POST). True of 48 of 83 cases; see item 14 and E1.
    - README and POST "0.22 and 0.25 at the birth" for I_K: the primary I_K is 0.2147, which rounds to 0.21. POST's own earlier paragraph says 0.21.
    - "Restricted to K with own fall at least 0.25 the values are unchanged": the points are; the fresh upper end moves from 0.025 to 0.042.
    - REVIEW §1 says the recount reproduced the known number "per load from the npz". The recount computes no known number (F7).
    - Citations of `sharedbirth/explore_fable.json` for 62/21/18, the adjusted d, the two-K null, the per-load range and the extremes. That file holds only the two line fits (F6).

## E. Exploratory checks (no frozen rule; seed 2; `explore_reader.json`)

E1. **d by the kind of K** (`→ d_by_K_kind`). d does not rise against older clusters; if anything the newer cluster depends more on an earlier-born cluster's drivers than on its own O*'s. So the "born together" qualifier does not protect or weaken the frozen reading.

| K | reads | cases (neurons) | d pooled | d primary | d fresh | I_K median per read | s_KJ median |
|---|---|---|---|---|---|---|---|
| born at J's load | 62 | 56 (27) | −0.012 [−0.036, 0.034] | 0.005 [−0.050, 0.109] | −0.014 [−0.078, 0.025] | 0.184 | 0.10 |
| born earlier | 21 | 21 (18) | −0.073 [−0.134, 0.021] | −0.071 [−0.134, 0.151] | −0.090 [−0.169, 0.068] | 0.308 | 0.16 |
| only an older cluster | 18 | 18 (15) | 0.000 [−0.054, 0.060] | −0.011 [−0.054, 0.023] | 0.098 [−0.118, 0.892] (5 cases) | 0.156 | 0.08 |
| older, either kind | 39 | 35 (28) | −0.030 [−0.073, 0.017] | −0.029 [−0.071, 0.011] | −0.073 [−0.169, 0.098] | 0.217 | 0.12 |

E2. **Per shared driver the deciding set leans to the older cluster.** Adjusted d is 0.062 [0.020, 0.090] on the fresh set, and the fresh O* term is 0.052 [−0.005, 0.113]. The raw tie on the fresh set comes from the K sharing more drivers with J (s_KJ 0.12 siblings and 0.18 non-siblings, against s_JO 0.09). The two statistics disagree on whether 0 is excluded, so a per-driver preference is neither established nor ruled out.

E3. **The per-neuron structure of the fresh interval.**
    - Negative medians: `L14N5001` −0.369 (3 cases), `L07N10364` −0.232 (3), `L20N8203` −0.159 (3), `L22N7806` −0.124 (2), `L22N7483` −0.118 (1).
    - Positive medians: `L27N8999` 0.220, `L30N6280` 0.133, `L25N8888` 0.102.
    - No neuron has more than 3 fresh cases, and dropping any one keeps the upper end at or under 0.042 (item 6).

E4. **Lineage of the 101 K.** 73 are siblings, 14 are J's O*'s O*, 2 are children of J, and 12 are other relations on the pole (`→ K_lineage`).

E5. **One K that only an older cluster defines has no birth showing it exists at t_b(J).** K c4 of `L23N10179+:c3` (t_b T_11) is the O* of `L23N10179+:c2`, born at T_12 (`→ only_O_K`). §2 makes it exist "by construction". Its own fall at T_11 is 0.650, so it is active there.

E6. **Out-of-range falls.** own′ above 1 on 3 cases (`L10N5687+:c3` 1.050, `L16N10459+:c3` 1.045, `L14N5001-:c0` 1.295) and K-own above 1 on 4 K reads (the same readouts re-paired). A fall above 1 means the pole's activation changed sign. No gate has a ceiling to flag it.

## F. Spec and process defects for the next author

F1. §2's existence rule admits clusters born at J's load without saying how many: 62 of 101. §3 should have counted them, and the 18 only-O* K should have been described as older, undated clusters. (REVIEW F3a has the first half.)

F2. Re-paired readouts. For every same-load pair the K-own and reverse arms are other cases' own′ and cross_K readouts (62 of 101 each). SPEC10's read found the same at T_15 (117 of 135), and SPEC11's text did not carry it forward. The next spec should state which reported quantities are re-pairings and test symmetry paired, not by comparing medians.

F3. The rule's verdict string "(at the birth the dependence is shared)" claims equality, which a one-sided line cannot test. An equivalence statement needs a two-sided band; on the fresh set the interval's lower end (−0.076) falls outside a ±0.05 band.

F4. Gates with a missing number under the repo's rule 4: `completeness` and `cancel_share` carry identity null. `positive_control` is one-sided (no ceiling), and own′ reaches 1.295.

F5. The `k_born_later` failing input runs the rule's existence function on the rule's own list. It does not test the comparison of a banked `cases.json` that keeps a later-born K against the rule.

F6. Exploratory numbers without an artifact. `explore_fable.json` holds only `line_one`, `line_with_O_term`, `pearson_r` and `n_reads`, and no script in the repo writes it. The 62/21/18 split, the adjusted d, the two-K null and its definition, the per-load range and the `L14N5001-` extremes are cited to it but are not in it. `explore_reader.json` here now holds them, with intervals.

F7. `scripts/review/fable_sharedbirth_recount.py` has a `try: ... except Exception: arms = []`, which hides an error against the repo's fail-loud rule. It computes no known number: it records `spec4_file` and nothing else. Yet its docstring and REVIEW §1 say it reproduces the known number.

F8. The raw ratio and the ratio per shared driver read in opposite directions on the fresh set (−0.014 against 0.062). The next spec should name in advance which one the headline sentence is about.

F9. §7's GPU row measured job wall time. The billed time is the cost figure everywhere else; the spec should name which one the row reads.

F10. `REVIEW_sharedbirth.md` is untracked at HEAD `835fcf4f3`, while RESULTS, CLAIMS and README cite it.

F11. Figure `fig1_sharedbirth.png`:
    - The third panel's x label says "out of 50" while the axis is the fraction |∩|/50.
    - The annotation box covers the top of the scatter, where the one read above 1 (I 1.035 at s 0.14) sits.
    - The dotted reference "one cluster split in two, 0.64" is `verdict_birth.json → reported.nulls.birth_shuffled` (0.640). SPEC4's ceiling′ at birth is `reported.ceilings.birth_primary_median_I` (0.649). Either the label or the key should change. I did not check what `birth_shuffled` holds.
    - The figure shows neither the fresh adjusted lean nor the paired asymmetry.

## What I could not verify

- The per-load known_number, completeness and capture_identity values and their failing inputs. These are job records that need the model.
- The S3 object count of 698 (no AWS call).
- The billed 0.401 h, beyond the operations record.
- The dry-run planted answers said to have proven the recount (Y1 0.228, Y1f −0.080).
- The real birth date of the 18 only-O* K, and whether K c4 of `L23N10179+:c3` was in place at T_11.
- The meaning of SPEC4's `nulls.birth_shuffled`.
- The CST-stamp offset, beyond the freeze tag time (2026-11-03 07:08:17Z) and the launch time in the operations record (07:10:17Z), which agree with the stated five-hour lead.

## G. Corrections recommended to the prose files

1. **RESULTS.md, header.**
   - Current: "Samples opened before any number (`1/t13/samples/arms.jsonl`: one case's six arms on one context; a context scored right, own′ 0.447 on ` dye` for `L18N2993-:c0` at T_7, and one scored wrong, own′ −0.036 on `ox` for `L22N8185-:c1` at T_12)."
   - Corrected: "Samples opened before any number (`1/t13/samples/arms.jsonl`: one case's six arms on one context; `1/t07/samples/arms.jsonl`: a context with a positive fall, own′ 0.447 on ` dye` for `L18N2993-:c0` at T_7; `1/t12/samples/arms.jsonl`: one with a negative fall, own′ −0.036 on `ox` for `L22N8185-:c1` at T_12)."
2. **RESULTS.md, Result 56.**
   - Current: "K's own fall at t_b(J) 0.534 [0.465, 0.607] and 0.555 [0.414, 0.643], 1 of 101 K under 0.25"
   - Corrected: "K's own fall at t_b(J) 0.534 [0.465, 0.607] and 0.555 [0.414, 0.643], 1 of 101 K under 0.25 (62 of the 101 K-own readouts are, bitwise, the same-load K's own′ readouts; the 18 K that are only an older cluster exist by §2's construction, and one of them, c4 of `L23N10179+:c3` at T_11, is the older cluster of a case born at T_12)"
3. **RESULTS.md, Result 57.**
   - Current: "I_O on these cases equals SPEC4's per-case birth ratio on the same cases (0.163 and 0.219; SPEC4's R1c over all its cases 0.207)."
   - Corrected: "I_O on these cases agrees with SPEC4's per-case birth ratio to a median of 0.004 per case (largest 0.040); the medians are 0.171 against 0.163 and 0.218 against 0.219 (SPEC4 over all its cases 0.207 and 0.257)."
4. **RESULTS.md, Result 57.**
   - Current: "Restricted to K with own fall at least 0.25 the values are unchanged."
   - Corrected: "Restricted to K with own fall at least 0.25 the points are unchanged (fresh −0.014 [−0.078, 0.042] without its one K under 0.25)."
5. **RESULTS.md, Result 57.**
   - Current: "The reverse arm (D′(J) on K's contexts) is 0.090 and 0.104, 0.21 and 0.24 of K's own fall, the same as I_K, so the dependence is symmetric between the two clusters at the birth as at T_15"
   - Corrected: "The reverse arm (D′(J) on K's contexts) is 0.090 and 0.104, 0.21 and 0.24 of K's own fall, near I_K's medians (0.21 and 0.25); paired per case, the reverse ratio minus I_K is −0.002 [−0.020, 0.016] on the primary and 0.025 [0.011, 0.089] on the fresh set, and 62 of the 101 reverse readouts are other cases' cross_K readouts re-paired, so the dependence is symmetric on the primary set and, by the paired interval, not on the fresh set (`sharedbirth/read/explore_reader.json → symmetry`)"
6. **RESULTS.md, Result 58(a).**
   - Current: "62 of the 83 were born at the same checkpoint as J and 21 earlier (by 1 to 4 grid loads), so "another cluster that exists at the birth" is mostly a cluster born at the same checkpoint, whose own drivers lower the pole on its contexts by 0.544 there, as J's lower J (0.544)."
   - Corrected: "62 of the 83 were born at the same checkpoint as J and 21 earlier (16 by one grid load, 5 by two to four); the 18 that are only an older cluster are older than J by definition and undated. So 62 of the 101 K reads are clusters born at J's checkpoint and 39 are older; on the 39 older ones d is −0.030 [−0.073, 0.017]. K's own fall (0.544) equals J's own′ (0.544) to every digit because the 62 same-checkpoint K-own readouts are those clusters' own′ readouts."
7. **RESULTS.md, Result 58(b).**
   - Current: "Per read, the ratio follows the overlap of the replaced set with D′(J) along one line for the older cluster and the others alike, I = 0.03 + 1.70 s (184 reads, Pearson r 0.78; the separate older-cluster term 0.022), as at T_15 (0.08 + 1.45 s); after adjusting for the overlap d is −0.005 on the primary and 0.062 on the fresh set."
   - Corrected: "Per read, the ratio rises with the overlap of the replaced set with D′(J), I = 0.03 + 1.70 s (184 reads, Pearson r 0.78; the separate older-cluster term 0.022 [−0.006, 0.052] pooled, 0.001 [−0.024, 0.030] primary, 0.052 [−0.005, 0.113] fresh), as at T_15 (0.08 + 1.45 s); after adjusting for the overlap d is −0.005 [−0.023, 0.022] on the primary and 0.062 [0.020, 0.090] on the fresh set, so on the deciding set the older cluster's drivers do more than their overlap predicts relative to the other clusters' (at T_15 the adjusted d was within ±0.02 on both sets)."
8. **RESULTS.md, Result 58, source citation.**
   - Current: "(`sharedbirth/explore_fable.json`, `recount_fable.txt`, `GRID11.md`)"
   - Corrected: "(`sharedbirth/explore_fable.json` for the line only; `sharedbirth/read/explore_reader.json` for the K kinds, the adjusted d, the two-K null, the per-load medians and the extremes; `recount_fable.txt`, `GRID11.md`)"
9. **RESULTS.md, Decision.**
   - Current: "replacing one of a neuron's clusters' drivers lowers the neuron on another by about a fifth of its own-driver fall at the newer cluster's birth and about a quarter at the end of training, in proportion to the drivers the two clusters share, with no preference for the cluster UNITE paired as the older one; this holds among the clusters UNITE's pairings link, and at the birth mostly against clusters born at the same checkpoint."
   - Corrected: "replacing one of a neuron's clusters' drivers lowers the neuron on another by 0.17 to 0.25 of its own-driver fall at the newer cluster's birth and 0.24 to 0.33 at the end of training, rising with the drivers the two clusters share; on the cluster UNITE paired as the older one the ratio is not larger than on the others by 0.05 (upper ends 0.025 and 0.028 at the birth); this holds among the clusters UNITE's pairings link; at the birth 62 of the 101 other clusters read were born at the newer cluster's checkpoint, and on the 39 older ones d is −0.030 [−0.073, 0.017] (exploratory); per shared driver the fresh set leans to the older cluster (overlap-adjusted d 0.062 [0.020, 0.090], exploratory)."
10. **RESULTS.md, Limits.**
    - Current: "62 of the 83 own-case K were born at the same checkpoint as J (the existence rule admits "at or before"), so the comparison seldom reads a cluster older than J by more than one load;"
    - Corrected: "62 of the 101 K reads are clusters born at the same checkpoint as J (the existence rule admits "at or before"), 21 were born earlier (5 by more than one load) and 18 are only an older cluster with no birth date; 62 of the 101 K-own and 62 of the 101 reverse readouts are other cases' own′ and cross_K readouts re-paired; the GPU row landed by its refuted-if column with the job wall (0.371 h) under its predicted interval [0.4, 1.2];"
11. **REVIEW_sharedbirth.md, opening paragraph.**
    - Current: "the known number against SPEC4's birth-load falls; it shares no code with `verdict_sharedbirth.py`"
    - Corrected: "it shares no code with `verdict_sharedbirth.py` (it does not compute the known number against SPEC4's birth-load falls; the Opus read reproduces it, 0.00142 against the next case's 0.0805)"
12. **REVIEW_sharedbirth.md, §1 table, last row.**
    - Current: "| known number against SPEC4 (pooled median abs diff; failing input) | 0.0014; 0.081 | reproduced per load from the npz |"
    - Corrected: "| known number against SPEC4 (pooled median abs diff; failing input) | 0.0014; 0.081 | not computed by the recount; the Opus read: 0.00142; 0.0805 (`read/recount_reader_seed2.json`) |"
13. **REVIEW_sharedbirth.md, F2.**
    - Current: "Those K are active at t_b(J) (own fall 0.544, equal to J's), so the comparison is between two clusters of the neuron at one checkpoint, not between an established cluster and a new one."
    - Corrected: "Those K are active at t_b(J) (own fall 0.544; for the 62 same-load K the K-own readout is that cluster's own′ readout, so the equality with J's 0.544 is by construction); 39 of the 101 K reads are older than J (21 born earlier, 18 only an older cluster), and on them d is −0.030 [−0.073, 0.017] (exploratory)."
14. **REVIEW_sharedbirth.md, F2.**
    - Current: "after adjusting for the overlap the fresh d is 0.062, so on the fresh set the older cluster's drivers do slightly more than their overlap predicts"
    - Corrected: "after adjusting for the overlap the fresh d is 0.062 [0.020, 0.090] (primary −0.005 [−0.023, 0.022]; the fresh older-cluster term 0.052 [−0.005, 0.113]), so on the deciding set the older cluster's drivers do more than their overlap predicts, by a point above the 0.05 line"
15. **REVIEW_sharedbirth.md, F2.**
    - Current: "The sibling split reads the same as the whole on both sets;"
    - Corrected: "The sibling split's points are close to the whole (−0.011 and −0.014), but the primary sibling interval [−0.072, 0.088] contains 0.05 and would read not separated;"
16. **REVIEW_sharedbirth.md, F2.**
    - Current: "The reverse arm equals I_K (0.21 and 0.24 of K's own fall), so the dependence is symmetric pairwise at the birth too."
    - Corrected: "The reverse ratio's medians (0.21 and 0.24) are near I_K's; paired per case they differ by −0.002 [−0.020, 0.016] on the primary and 0.025 [0.011, 0.089] on the fresh set, and 62 of 101 reverse readouts are other cases' cross_K readouts re-paired."
17. **REVIEW_sharedbirth.md, §3.**
    - Current: "with no preference for the older cluster, and at the birth mostly against clusters born at the same checkpoint."
    - Corrected: "with the older cluster's ratio not larger by 0.05; at the birth 62 of 101 K reads are clusters born at J's checkpoint, and on the 39 older ones d is −0.030 [−0.073, 0.017] (exploratory)."
18. **REVIEW_sharedbirth.md, §3.**
    - Current: "a comparison against clusters older than J by more than one load would need cases whose pole has an earlier-born cluster among the items (21 K reads here)"
    - Corrected: "a confirmatory comparison against older clusters needs more cases: the bank holds 39 older K reads (21 dated, 5 of them by more than one load; 18 only an older cluster), on which the exploratory d is −0.030 [−0.073, 0.017]"
19. **CLAIMS.md, U58.**
    - Current: "At the birth the ratio follows the shared drivers along one line for the older cluster and the others alike (I = 0.03 + 1.70 s, r 0.78); the old–new pairing is dropped at the birth too, and the headline holds at the birth and at the end of training. | `sharedbirth/explore_fable.json`; `REVIEW_sharedbirth.md` F2"
    - Corrected: "At the birth the ratio rises with the shared drivers (I = 0.03 + 1.70 s over 184 reads, r 0.78); one line fits O* and K on the primary set (older-cluster term 0.001 [−0.024, 0.030]), while on the fresh set the overlap-adjusted d is 0.062 [0.020, 0.090]; the old–new pairing is dropped at the birth on the raw ratio. | `sharedbirth/explore_fable.json` (line); `sharedbirth/read/explore_reader.json`"
20. **README.md, answer line.**
    - Current: "in proportion to the drivers they share (the newer cluster on the older cluster's drivers 0.24 to 0.30 at the end of training and 0.17 to 0.22 at its birth; on the pole's other clusters' drivers 0.24 to 0.33 at the end and 0.22 to 0.25 at the birth;"
    - Corrected: "rising with the drivers they share (the newer cluster on the older cluster's drivers 0.24 to 0.30 at the end of training and 0.17 to 0.26 at its birth, 0.17 and 0.22 on the 83 cases with another existing cluster; on the pole's other clusters' drivers 0.24 to 0.33 at the end and 0.21 to 0.25 at the birth;"
21. **README.md, answer line.**
    - Current: "(SPEC11, where most of those clusters were born at the same checkpoint)"
    - Corrected: "(SPEC11, where 62 of the 101 clusters read were born at the same checkpoint; on the 39 older ones the difference is −0.030 [−0.073, 0.017], exploratory)"
22. **POST_full.md, "The same comparison at the birth".**
    - Current: "As at the end of training, the ratio follows the drivers the two clusters share, along one line for the older cluster and the others alike, and it is symmetric between the two clusters. One thing the birth reading is not: a comparison against long-established clusters. Of the 83 other clusters that are themselves a case's newer cluster, 62 were born at the same checkpoint as the cluster read, and 21 earlier by one to four checkpoints; all are active there (their own drivers lower the neuron on their passages by 0.54, as the newer cluster's do on its). So at the birth the measured dependence is between clusters of one neuron born together, and the old–new pairing is dropped there too."
    - Corrected: "As at the end of training, the ratio rises with the drivers the two clusters share (one line over all reads, r 0.78); on the new cases the older cluster's drivers do more than their overlap predicts (adjusted difference 0.062 [0.020, 0.090], exploratory), and replacing the newer cluster's drivers lowers the other cluster about as much in return on the seen cases and by 0.025 [0.011, 0.089] more on the new ones. Of the 101 other clusters read, 62 were born at the same checkpoint as the cluster read, 21 earlier by one to four checkpoints, and 18 are older clusters of other cases with no date of their own; on the 39 older ones the paired difference is −0.030 [−0.073, 0.017] (exploratory), no larger than on the clusters born together, so the old–new pairing is dropped at the birth too."
23. **POST_full.md, "What the program now says".**
    - Current: "and by 0.22 and 0.25 at the birth (SPEC11), in proportion to the drivers the two clusters share, and the dependence is symmetric between the two clusters."
    - Corrected: "and by 0.21 and 0.25 at the birth (SPEC11), rising with the drivers the two clusters share; the dependence is symmetric between the two clusters at the end of training and on the seen cases at the birth."
    - Also current: "(at the birth, mostly between clusters born at the same checkpoint)". Corrected: "(at the birth, 62 of 101 against clusters born at the same checkpoint)".
24. **NEXT.md, item 10 and the order paragraph.**
    - Current (item 10): "the dependence is symmetric pairwise, and 62 of the 83 own-case K were born at the same checkpoint as J, so the comparison is mostly between two clusters born together."
    - Corrected: "the reverse ratio matches I_K paired on the primary set (−0.002 [−0.020, 0.016]) and exceeds it on the fresh (0.025 [0.011, 0.089]); 62 of the 101 K reads were born at J's checkpoint, and on the 39 older K the difference is −0.030 [−0.073, 0.017] (exploratory)."
    - Current (order paragraph): "a comparison against clusters older than the newer one by more than one grid load, which needs items whose pole has such a cluster"
    - Corrected: "a comparison against clusters older than the newer one by more than one grid load, which needs items whose pole has such a cluster (the bank holds 5 dated reads and 18 undated older clusters, read exploratorily in `sharedbirth/read/`); a pre-registered choice between the raw ratio and the ratio per shared driver, which read −0.014 and 0.062 on the fresh set".

The JOURNAL's last entry cites `explore_fable.json` for numbers the file does not hold. A journal is a dated record, so the fix is a new dated entry pointing to `sharedbirth/read/explore_reader.json`, not an edit of the old entry.
