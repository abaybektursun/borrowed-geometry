# SPEC10 (sharedinputs): different-model read, 2026-11-02 (Opus 5.5)

The frozen outcome reproduces: X1f (fresh, the deciding set) is −0.046 [−0.091, 0.030] at seed 2, the same as the verdict. Its upper end is 0.030 at every seed from 0 to 9, so H_old is refuted by the frozen rule. The write-up cannot be closed as written. It needs the 31 corrections in §3, mostly to the restated headline.

Read-only on the bank `sharedinputs/1/t15/` (833 falls npz, `cases.json`, `metrics.json`, `samples/`), on `inputs/birth_items.json`, on SPEC4's `results/birth/verdict_birth.json` and on SPEC6's T_15 falls. Every script is in this directory and shares no code with `verdict_sharedinputs.py` or `scripts/review/fable_sharedinputs_recount.py`:

- `read_recount.py <seed>`: falls from the npz, the case list rebuilt from §3/§5, I_O, I_K, d, the rules, the reported items, the known number, the K facts. Outputs: `read_recount_seed{0,1,2}.json`.
- `read_gates.py`: B_t rebuilt, the exclusion's failing input, the identity arm, a_before across arms, the parent–child pairs. Output: `read_gates.json`.
- `read_duplicates.py`: whether a reverse or K-own readout is another case's arm. Output: `read_duplicates.json`.
- `read_explore.py`: overlaps, the K kinds, the two-K null, dependence against overlap. Output: `read_explore.json`.
- `read_lineage.py`: whether K is in J's lineage. Output: `read_lineage.json`.
- `read_pooled.py`: the pooled d and the seed sensitivity. Output: `read_pooled.stdout`.

Two departures from the brief:

- Document identity used `doc_offsets.npy` from the harvest bank at `~/projects/interp_research-neurons-harvest/...`. That path is outside the worktree. It was read only, and SPEC9's read used the same file.
- One read-only `git log` on `POST_full.md` was run by mistake. No other git command was run.

## 1. Recount table

My code at seed 0 reproduces every verdict number and interval to three decimals. The table compares the verdict (seed 0), the coordinator's recount (seed 1) and this read (seed 2). Intervals are a 95% percentile bootstrap over neurons with 2,000 draws.

| quantity | verdict, seed 0 | recount, seed 1 | this read, seed 2 |
|---|---|---|---|
| case list; K reads | 107 (64 on 28 neurons, 43 on 17); 135 | 64; 43 | rebuilt from §3/§5: equal to `cases.json`, 107 and 135 |
| falls from npz against metrics.json | equal within 1e-6 | – | max diff 0.0 over all 833 arms |
| own′ median, primary; fresh | 0.508; 0.480 | 0.508; 0.480 | 0.508; 0.480 |
| random′ median | 0.009; 0.016 | – | 0.009; 0.016 |
| cancelled at this load (swapped) | 0; 0 (1.0; 1.0) | 0; 0 | 0; 0 (1.0; 1.0) |
| I_O primary | 0.242 [0.198, 0.333] | 0.242 [0.198, 0.333] | 0.242 [0.198, 0.333] |
| I_O fresh | 0.255 [0.156, 0.363] | 0.255 [0.157, 0.363] | 0.255 [0.157, 0.363] |
| I_K primary | 0.242 [0.149, 0.353] | 0.242 [0.156, 0.353] | 0.242 [0.149, 0.353] |
| I_K fresh | 0.332 [0.168, 0.433] | 0.332 [0.187, 0.433] | 0.332 [0.187, 0.433] |
| **X1**, d primary | 0.028 [0.002, 0.104], not separated | 0.028 [0.002, 0.104] | 0.028 [−0.004, 0.104], not separated |
| **X1f**, d fresh | −0.046 [−0.091, 0.030], H_old refuted | −0.046 [−0.087, 0.030] | −0.046 [−0.091, 0.030], H_old refuted |
| d over every listed case | same as the rule (none cancelled) | 0.028; −0.046 | same |
| share I_O > I_K primary | 0.609 [0.500, 0.719] | 0.61 | 0.609 [0.493, 0.721] |
| share I_O > I_K fresh | 0.442 [0.326, 0.561] | 0.44 | 0.442 [0.320, 0.564] |
| K's own fall primary; fresh | 0.514 [0.478, 0.599]; 0.465 [0.368, 0.582] | 0.514; 0.465 | 0.514 [0.478, 0.599]; 0.465 [0.368, 0.582] |
| reverse fall primary; fresh | 0.109 [0.080, 0.161]; 0.149 [0.079, 0.205] | 0.109; 0.149 | 0.109 [0.080, 0.161]; 0.149 [0.079, 0.210] |
| reverse ratio primary; fresh | 0.234 [0.167, 0.337]; 0.332 [0.144, 0.475] | – | 0.234 [0.172, 0.341]; 0.332 [0.148, 0.479] |
| sibling d primary (cases; K) | 0.017 [−0.012, 0.107] (41; 44) | – | 0.017 [−0.008, 0.107] (41; 44) |
| non-sibling d primary | 0.045 [−0.024, 0.128] (27; 33) | – | 0.045 [−0.024, 0.120] (27 on 14 neurons) |
| sibling d fresh | −0.063 [−0.173, 0.028] (38; 44) | – | −0.063 [−0.141, 0.026] (38 on 16 neurons) |
| non-sibling d fresh | 0.014 [−0.543, 0.030] (11; 14) | – | 0.014 [−0.543, 0.030] (11 on 4 neurons) |
| cross_K median per K read | 0.108; 0.144 | – | 0.108; 0.144 |
| known number against SPEC6 (own′, cross_O, 64 cases) | median 0, next case 0.080 | 0.0000 | median 0, max 0, next case 0.080 |
| job wall; launch to STATUS | 0.159 h | – | 0.159 h (120.1 + 70.9 + 380.6 s); 0.186 h (671 s, operations record) |

**Seeds.** Every point value is equal across the three seeds. Interval ends differ by up to 0.019; the largest gap is I_K fresh's lower end, 0.168 against 0.187. The rule readings are the same at every seed:

- X1's lower end is 0.002 at seeds 0 and 1, −0.004 at seed 2, and 0.002 to 0.005 at seeds 3 to 9.
- X1f's upper end is 0.030 at every seed from 0 to 9.

## 2. Gate tests: could each gate fail, and was each failing input a real test?

| gate | value | failing input | real test? |
|---|---|---|---|
| known_number, completeness, capture_identity (T_15) | 0; 0.0010; 0 | 0.195; 0.324; 0.358 (wrong layer) | Yes. These are the job's records; the wrong-layer values cannot be recomputed offline. |
| known_spec6 | 0 (my recount: median 0, max 0) | the next case's falls, 0.080 against the line 0.01 | Yes. The reproduction is bitwise. |
| exclusion | 0 members of B_t (3,412) in any set | the unexcluded top 50 holds 1,211 B_t members in 409 of 619 ranked sets | Yes. Recomputed: every ranked D′ is the first 50 of its top-200 bank outside B_t. |
| positive_control, primary; fresh | 0.508; 0.480 | random′ 0.009; 0.016 | Yes. Identity arm: maximum change 0 in every identity file. |
| cancel_share, primary; fresh | 0; 0 | own′ and random′ swapped: 1.0; 1.0 | Yes. |
| k_validity | 0 | every K replaced by J: 107 of 107 fail | Yes, but narrow. The failing input exercises only the index check (K = J). The context check has no registered failing input. I re-ran it: 0 reads off their own cluster's 12 capped contexts. No check covers documents. |

Two further checks:

- a_before is identical across every arm read on the same contexts (maximum difference 0).
- The rule had room. X1f's interval is about 0.12 wide, so any of its three outcomes could have been read.

**The K list against §3.**

- Every K is a cluster (c or o_star) of another live case on the same pole.
- No K equals J or O* by index, and no K is outside the live clusters.
- The rebuilt list equals the banked list case for case.

**Siblings** (K is the J of a live case with the same O*): 88 of 135 K reads. That is 44 of 77 on the primary set and 44 of 58 on the fresh set. The cases with at least one sibling K number 41 of 64 and 38 of 43.

**The other K kinds:**

- child of J (the K's O* is J): 17;
- O*'s own O*: 14;
- other: 16.

127 of 135 K are in J's lineage, meaning connected to J through UNITE's (c, o_star) pairings. The 8 K outside it are on 2 primary neurons. The fresh set has none outside.

**Context and document overlap.**

- No K shares a marked token with J or O*.
- 12 of 135 K share a document with J. In 7 of them the 256-token windows overlap. On L24N7411+, 11 windows overlap and I_K is 0.96 and 0.98.
- 2 K share a document with O*, with 1 overlapping window.
- No case shares a document between J and O*. The items were selected document-disjoint for J and O*, but not for J and K.

**Duplicated readouts.**

- 117 of 135 reverse arms are bitwise another case's arm: 100 are that case's cross_K, 17 its cross_O.
- 117 of 135 K-own arms are bitwise another case's own′.
- Only the 18 K carried solely as another case's O* give new reverse and K-own readouts.

## 3. Corrections

Each item gives the location, the sentence, and the correction.

**RESULTS.md, SPEC10**

1. **Header, "Recount … (seed 1; every number equal)".** Point values are equal, but four interval ends differ: I_K primary's lower end (0.149 against 0.156), I_O fresh's (0.156 against 0.157), I_K fresh's (0.168 against 0.187) and d fresh's (−0.091 against −0.087). REVIEW's own table shows these gaps.
2. **Result 53, "K's own fall 0.514 … and 0.465 …, so the other clusters are real clusters with their own drivers".**
   - 117 of 135 K-own readouts are bitwise another case's own′, because those K are that case's J. Only 18 are new readouts.
   - The reading shows that D′(K) lowers P on K's contexts as D′(J) does on J's. "Real clusters" overstates this; the Phase 0 caveat applies.
3. **Result 54's title, "as much as on the older task's".**
   - The frozen rule shows that O*'s excess is under 0.05 on the fresh set. d is −0.046 [−0.091, 0.030], and the interval contains 0.
   - On the primary set the medians coincide (0.242 and 0.242). But the paired d is +0.028 [0.002, 0.104] (seed 2: [−0.004, 0.104]), and I_O > I_K in 61% of cases.
   - The pooled exploratory d is 0.020 [−0.019, 0.051], which contains the line.
   - Corrected: "on the deciding set the newer cluster's dependence on the older cluster's drivers is not larger than on the other clusters' by 0.05 (43 cases, 17 neurons); the discovery set did not separate and leaned the other way."
4. **Result 54, "the dependence runs both ways at about the same size".** The comparison is not named.
   - The matching quantity is I_K for the same pair of clusters read in the other direction. Paired per K, the difference is −0.001 [−0.027, 0.034] on the primary set (77 K) and 0.006 [−0.000, 0.010] on the fresh set (58 K). Spearman is 0.73 and 0.79, and 44% and 66% of pairs are within 0.1.
   - 117 of the 135 reverse readouts are other cases' cross_K or cross_O readouts. So the set-level reverse numbers (0.234 and 0.332) are I_K's readouts re-paired; the per-K medians on the primary set are identical, 0.233 and 0.233. Only the pairwise comparison carries information.
   - On the 17 parent–child pairs read both ways, new-on-old is 0.289 and old-on-new 0.334. The paired difference is −0.008 [−0.066, 0.043], so no direction is visible.
5. **Result 54, "All six §7 rows landed".** Add the two points outside their predicted intervals: I_K fresh, 0.332, is above [0.15, 0.33]; the GPU time, 0.16 h job wall (0.19 h launch to STATUS), is below [0.25, 0.7]. SPEC9's write-up lists such points.
6. **Result 55, "0.29 on all 150 primary cases in SPEC4 and SPEC6".**
   - SPEC4's R1c15 is 0.294 [0.229, 0.345] on 150 cases.
   - SPEC6's free-scale re-read is 0.302 [0.237, 0.378] on 113 finite cases.
   - "0.24 here" is the 64 primary cases with another cluster; the 43 fresh cases give 0.255.
7. **Result 55, "the same ratio against the drivers of any other cluster of the neuron is 0.24 and 0.33".**
   - K are the 1 or 2 clusters per case that are themselves the J or O* of another live case on the pole.
   - 127 of 135 K are on J's lineage: 88 siblings, 17 children of J, 14 O*'s O*, and 8 others in the lineage.
   - The 8 K outside the lineage (2 primary neurons) have a median driver overlap with J of 0.04 and a median I_K of 0.061. The two-neuron null is 0.065.
   - Per K, the ratio runs from 0.02 at the 10th percentile to 0.64 at the 90th; 19% of K are below 0.065.
   - Corrected: "the median over cases of the same ratio against the drivers of the 1 to 2 other clusters of J's lineage is 0.24 (primary) and 0.33 (fresh)."
8. **Result 55 and the Decision, "its tasks run through shared inputs".** This drops "partly". The ratio is about a quarter of the own fall and the shared fraction about an eighth of the top-50 drivers. It also uses "task", which SPEC4 §0 retired.
   - Corrected: "a neuron's clusters share about an eighth of their top-50 drivers. Replacing one cluster's drivers lowers the neuron on another by about a quarter of the fall its own drivers cause, in proportion to the drivers they share, whether or not the other cluster is older. This is read at T_15, on clusters linked by UNITE's pairings."
9. **Decision.** Add three facts:
   - the discovery set leaned to O* (+0.028, lower end 0.002 at seed 0);
   - the pooled exploratory interval [−0.019, 0.051] contains the line;
   - the K comparison exists at T_15 only, so the birth value 0.21 has no K comparison.
10. **Limits, "41 of 64 primary and 38 of 43 fresh K reads share the case's O*".** Those counts are cases with at least one sibling K. The sibling K reads are 44 of 77 primary and 44 of 58 fresh, 88 of 135 in all.
11. **Limits, "the sibling split shows no difference".** Not supported.
    - Primary: siblings 0.017 [−0.012, 0.107] against non-siblings 0.045 [−0.024, 0.128].
    - Fresh: siblings −0.063 [−0.173, 0.028] on 38 cases, against non-siblings 0.014 [−0.543, 0.030] on 11 cases and 4 neurons. That interval is degenerate, so the fresh non-sibling arm cannot be read.
    - The fresh outcome is carried by the sibling K, which are 44 of the 58 fresh K reads.
12. **Limits, missing items:**
    - (a) Cross_K partly replays cross_O. D′(K) shares a median 0.12 (mean 0.15) of its drivers with D′(O*), and 127 of 135 K share at least one. 44% of the drivers D′(K) shares with D′(J) are also in D′(O*), with a mean triple overlap of 0.07. The two arms ablate a common core.
    - (b) 12 of 135 K share a document with J, 7 with overlapping windows. J–O* pairs are document-disjoint by selection and J–K pairs are not. §8 promised this flag, and it is not reported. Without these K, d is −0.020 [−0.122, 0.037] on the fresh set and 0.029 [0.009, 0.111] on the primary set (seed 2), so X1f's reading is unchanged.
    - (c) 117 of 135 reverse and K-own readouts are other cases' arms (items 2 and 4).
    - (d) 127 of 135 K lie on J's lineage (item 7).

**REVIEW_sharedinputs.md**

13. **F1, "on the primary set the two are equal (0.242 and 0.242)".** This holds for the medians only. The paired d is +0.028 [0.002, 0.104], and I_O > I_K in 61% of cases.
14. **F1, "The reverse arm shows the symmetry".** As item 4.
15. **F1, "K is a real cluster (its own fall 0.51 and 0.47, like J's)".** The fresh value 0.465 rounds to 0.46, as the figure shows. For the same value: Result 53 gives 0.465, the journal 04:45 gives 0.47, POST gives "0.47 to 0.51", and CLAIMS T53 gives 0.47. The rest of the sentence: as item 2.
16. **F1, "ablating any cluster's drivers lowers the pole on any other cluster by about a quarter of its own fall".**
    - A quarter is the median. Per K, the 10th to 90th percentile is 0.02 to 0.64, and 27% of K are under 0.10.
    - The ratio follows the shared-driver count, I ≈ 0.08 + 1.45 s, with one line for O* and K (§4, D1).
17. **F2, "the halves' ceiling (0.65 to 0.67)".** SPEC4's ceilings are 0.649 at birth on the primary set, 0.672 at T_15 on the primary set and 0.683 at birth on the fresh set: 0.65 to 0.68.
18. **F3(b), "the sibling split is flat".** As item 11.
19. **Disposition, "refinements of a settled reading".** The reading is not settled:
    - the discovery set leaned to O*;
    - the pooled d sits at the line;
    - the K are almost all on J's lineage.

    F3(c)'s per-case null is in the bank (§4, D3).

**NEXT.md item 9, and CLAIMS T54**

20. **"equals or exceeds".** Corrected: "is not smaller by 0.05 or more on the fresh set (d −0.046 [−0.091, 0.030]; medians 0.332 against 0.255); on the primary set the paired d is +0.028 [0.002, 0.104], not separated." T54 has the same wording.
21. **"the reverse arm is symmetric (0.23 to 0.33 of K's own fall)".** As item 4.
22. **The record entry.**
    - It says "line of 0.05 (set on SPEC4's control data: half the gap between I′ at T_15 and the null′)". Half that gap is (0.294 − 0.065)/2 = 0.115, and SPEC10 §6 gives a different basis for 0.05.
    - Its refuting observation ("interval containing 0 or below the line") is not the frozen rule. Under it, the primary interval [0.002, 0.104] would not refute.
    - "The read's 44 of the 108" became 43 of 107 after the amendment.
    - Mark the entry as superseded by §6.

**README.md**

23. **Answer line, "equals its dependence on the drivers of any other cluster of the same neuron (0.24 to 0.33)".** "Equals" and "any" are overstated (items 3 and 7). "0.24 to 0.29 at the end of training" should read 0.24 to 0.30, since SPEC6 gives 0.302. The 0.21 birth value sits beside a comparison made at T_15 only. "Run through shared inputs" needs item 8's wording.
    - Corrected: "…is not larger, by the frozen 0.05 line on the fresh set, than its dependence on the drivers of the 1 to 2 other clusters UNITE's pairings link to it (0.24 primary, 0.33 fresh; T_15 only)…".
24. **Banks table, "846" files for SPEC10.** The local bank holds 843 files, and the journal says 843. 846 is probably the S3 object count; SPEC9's row has the same gap, 384 against the journal's 379. State which count it is. This cannot be checked offline.

**POST_full.md**

25. **Line 3.** "Revised … after eight different-model reads and the eighth pre-registration" is stale. The source list lacks SPEC9 and SPEC10, and the word count is stale.
26. **The headline paragraph (line 5), "Yes under the rule fixed in the second pre-registration; … the yes is partial, 0.23 …".** It has not changed since SPEC2. It still answers the title question "yes", while the SPEC9 section, the SPEC10 section and the closing paragraph say the dependence is not specific to the first task. The SPEC9 section's "the headline above is restated accordingly" points to a restatement that is not there. The journal 04:45 says POST's headline was written.
    - The bold opening must carry the outcome, for example: "Partly, and not specifically: at T_15 the newer cluster's dependence on the older cluster's drivers (0.24 to 0.26) is not larger than its dependence on the drivers of the other clusters of its lineage (0.24 to 0.33; fresh paired difference −0.046 [−0.091, 0.030])."
27. **SPEC10 section.**
    - "the dependence on the other cluster's drivers (0.33) exceeds the dependence on the older task's (0.26)": these are point medians, and the paired interval contains 0, so "exceeds" is not shown.
    - "on the seen cases the two are equal (0.24 and 0.24)": the medians are equal; the paired d is +0.028 [0.002, 0.104].
    - "lowers the neuron on the other cluster by the same proportion": as item 4.
    - "The other clusters are real tasks by the same instrument (… 0.47 to 0.51)": the values are 0.46 to 0.51. "Real tasks" contradicts the post's own definition and Phase 0.
28. **"What the program now says".**
    - "two unrelated neurons share 0.06 at most": 0.06 is the null's 95th percentile, not a maximum.
    - "lowers the newer task's output by 0.21 at the birth and 0.24 to 0.29": these are ratios of falls, not falls. Here the absolute cross_O fall is a median 0.12 of the activation. Corrected: "by 0.21 (birth) and 0.24 to 0.30 (T_15) of the fall its own drivers cause."
    - "ablating any other task's drivers … lowers it by the same amount": as items 3 and 7.
    - "the dependence runs both ways": as item 4.
    - "a property of the neuron, not of the old–new pair": "not of the old–new pair" is supported (§4). "A property of the neuron" is not separated from "a property of the clusters UNITE's pairings link": 127 of 135 K are on J's lineage, and the 8 outside read 0.061.

**Figure and journal**

29. **`fig1_sharedinputs.png`.** The primary panel's title says "the dependence is shared", but X1 reads "not separated". The title should give each set's own rule reading. The annotation box also overlaps the ceiling label.
30. **Journal 04:45.**
    - "Recount under seed 1 equal on every number": as item 1.
    - "the sibling split flat": as item 11.
    - "K's own fall 0.51 and 0.47": the fresh value is 0.46.
31. **Journal 03:55, "the 64 primary and 43 fresh live cases".** The draft at 03:50 listed 108 cases (44 fresh). 43 is the 04:15 amendment's count, so the entry carries a later number.

**Costs.** These statements check out against `metrics.json` and `infra/aws_pg/operations/2026-11-03_reuse_sharedinputs_run.md`:

- 0.19 h from launch to STATUS (671 s);
- 0.16 h of job wall time;
- 16,312 readouts, 3,722 captures and 4.86 M tokens;
- the study at 9.81 h before the run and 10.00 h after (README: 9.996; the README's rounded components sum to 9.994, which is rounding).

The spec itself is inconsistent: §3 gives about 0.2 GPU-h, while §7 and §9 give 0.4. The only cost correction is item 5.

## 4. Exploratory checks (seed 2, after the frozen reading)

**D1. The dependence follows the shared drivers, and one line fits O* and K.** Here s is the overlap |D′(X) ∩ D′(J)|/50 and I is the ratio.

- A pooled OLS of I on s over both arms gives I = 0.066 + 1.51 s on the primary set (141 points) and 0.092 + 1.40 s on the fresh set (101 points).
- An added arm-O* term is +0.005 on the primary set and −0.017 on the fresh set.
- Spearman of I against s is 0.82 for O* and 0.84 (primary) and 0.71 (fresh) for K.
- With zero shared drivers, I is 0.025 for O* (8 cases) and 0.050 for K (13 K). These are at the two-neuron null.
- Per case, d tracks the overlap difference s_JO − mean s_KJ (Spearman 0.72 and 0.73). That difference is 0.005 [0.000, 0.050] on the primary set and −0.040 [−0.080, 0.040] on the fresh set, which are SPEC9's read's d_third numbers.
- After overlap adjustment, d is 0.011 [−0.032, 0.040] on the primary set and −0.016 [−0.054, 0.044] on the fresh set. Both intervals are below 0.05, but the line was fitted on the same data.

What this means:

- The dependence runs through the shared top-50 drivers, by the same map for O* and K, which supports "shared inputs" as the mechanism.
- The ablation adds little beyond SPEC9's overlap result. SPEC9's fresh d_third of −0.040 times the slope of 1.40 gives −0.056; the observed d is −0.046.

**D2. Cross_K partly replays cross_O.** Per K, the median overlaps are s_KO 0.12 and s_JO 0.12. 44% of D′(K) ∩ D′(J) lies in D′(O*). Restricting to K with s_KO at or below the median of 0.12 gives d = 0.012 [−0.072, 0.095] on the primary set (33 cases) and −0.020 [−0.091, 0.114] on the fresh set (24 cases). Neither set separates, because the restriction costs power.

**D3. A per-case null from two K.** 28 cases have two K (13 primary, 15 fresh, 10 neurons).

- |I_K1 − I_K2| has a median of 0.116 [0.056, 0.249] and a 95th percentile of 0.45.
- |I_O − I_K| on the same cases has a median of 0.139 [0.072, 0.170].
- The paired difference is −0.053 [−0.113, 0.007].

O* is no farther from the K than two K are from each other.

**D4. Lineage and K kind.**

| restriction | primary | fresh |
|---|---|---|
| excluding children of J | 0.024 [−0.005, 0.104] | −0.056 [−0.113, 0.028] |
| siblings only | 0.017 [−0.008, 0.107] | −0.063 [−0.141, 0.026] |

Per-K medians of d, both sets pooled: siblings −0.004 (88 K), children of J 0.015 (17), O*'s O* 0.121 [−0.068, 0.191] (14), others −0.011 (16).

The 8 K outside J's lineage (primary only) have overlap 0.04 and I_K 0.061, with values from −0.035 to 0.29. These data cannot tell "a property of the neuron" from "a property of the lineage UNITE linked".

**D5. Pooled.** Over the 107 cases on 45 neurons, d is 0.020 [−0.019, 0.051] at seed 0. Seeds 1 and 2 give the same point with lower ends of −0.018 and −0.016. I_O is 0.250 and I_K 0.273.

## 5. Verdict

The bank, the gates and the frozen rule reproduce. My code reproduces the verdict exactly at seed 0. Every gate failed on its registered input; the K check's input exercises only the index test. X1f reads H_old refuted at every seed from 0 to 9, so the pre-registered outcome stands. On the deciding set, the newer cluster's dependence on the older cluster's drivers is not larger than its dependence on the other clusters' by 0.05.

The write-up cannot be closed as written. The restated headline overstates on five points:

- "equals": the fresh medians are 0.33 against 0.26 and the paired interval contains 0; the primary set leans to O* at 0.028 [0.002, 0.104]; the pooled d sits at the line.
- "any other cluster": 127 of 135 K are on J's UNITE lineage, and the 8 outside it read 0.061, at the null.
- "run through", without "partly".
- "tasks".
- "runs both ways": 117 of 135 reverse readouts are other cases' cross arms.

Beyond the headline, four further errors:

- The Limits miscount the siblings and misstate the sibling split.
- The recount is called equal on every number when four interval ends differ.
- POST's bold opening still answers "yes".
- POST's closing paragraph misstates units and the null's 95th percentile.

The exploratory checks support the narrower reading. The dependence follows the count of shared top-50 drivers along one line for O* and K, with an O* term of +0.005 and −0.017. The overlap-adjusted d is within ±0.02 on both sets. O* differs from the K no more than two K differ from each other. So "not specific to the old–new pair" holds, while "a property of the neuron" was not tested beyond J's lineage.

With corrections 1 to 31 applied, the result can be closed as follows: at T_15, the newer cluster's dependence on the older cluster's drivers is not larger, by the frozen 0.05 line on the fresh set, than its dependence on the drivers of the other clusters UNITE's pairings link to it, and the dependence follows the drivers they share.
