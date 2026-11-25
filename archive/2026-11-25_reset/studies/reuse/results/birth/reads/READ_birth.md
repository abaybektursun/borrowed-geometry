# READ_birth: different-model read of REUSE SPEC4 (birth), 2026-11-02

Reader: Opus 5.5, read-only on `/Users/abaybektursun/projects/interp_research-reuse`. Spec checked unchanged since `reuse-freeze-4` (`38586ebda`); `verdict_birth.py`, `verdict.py`, `verdict2.py` and `unite_stats.py` unchanged from the freeze to HEAD; the verdict ran at `91afec89d`, an ancestor of HEAD.

My code (it shares nothing with `verdict_birth.py` or `fable_birth_recount.py`), all in this folder:
- `recompute.py` writes `recompute.json`, `recompute.out` and `part_a_rows.json`. Bootstrap over neurons with seed 2 and 2,000 draws. Nulls resampled over pairs within tercile. Weighted quantiles by inverted CDF on exact integer weights.
- `exclusion.py` writes `exclusion.out`.
- `longsent.py` writes `longsent.out`.

## 1. Numbers: my recount beside the verdict and the coordinator's recount

| quantity | this read (seed 2) | verdict (seed 0) | recount (seed 1) | point disagreement over 0.005 |
|---|---|---|---|---|
| live: primary at birth / at T_15 / fresh | 149 / 150 / 91 | same | same | none |
| live load weights t06..t13 | 2, 3, 9, 18, 13, 28, 41, 35 | same | same | none |
| positive control own′ (random′), primary; fresh | 0.5436 (0.0016); 0.5359 (0.0004) | same | same | none |
| cancelled: primary; fresh | 1 of 150; 2 of 93 | same | same | none |
| I′ at birth, primary | 0.2075 [0.1556, 0.2968] | 0.2075 [0.1556, 0.2909] | 0.2075 [0.1556, 0.2968] | none |
| I′ at birth, fresh | 0.2570 [0.1993, 0.3354] | 0.2570 [0.1993, 0.3480] | 0.2570 [0.1977, 0.3480] | none |
| I′ at T_15, primary | 0.2936 [0.2305, 0.3455] | 0.2936 [0.2289, 0.3455] | 0.2936 [0.2289, 0.3458] | none |
| null′ at birth; p95 | 0.0120 [0.0026, 0.0242]; 0.1722 | 0.0120 [0.0023, 0.0239]; 0.1722 | 0.0120 [0.0027, 0.0238]; 0.1722 | none |
| null′ at T_15; p95 | 0.0646 [0.0330, 0.0864]; 0.3759 | 0.0646 [0.0337, 0.0881]; 0.3759 | **0.0701** [0.0386, 0.0961]; 0.3759 | the recount, by 0.0055 (cause in item 11) |
| shuffled null′ p95: birth; T_15 | 0.9791; **0.9721** | 0.9791; **0.9772** | 0.9791; 0.9721 | the verdict, by 0.0050, on a failing-input value only (item 11) |
| ceiling′ median: birth (138); T_15 (129); fresh (31) | 0.6486; 0.6718; 0.6832 | same | same | none |
| room-c; shuffled | 0.4765; −0.3304 | same | same | none |
| room-c15; shuffled | 0.2959; **−0.3003** | 0.2959; **−0.3053** | 0.2959; −0.3003 | the verdict, 0.0050 (item 11) |
| R1c; R1c15 | no overlap, real higher; same | same | same | none |
| M1 foreign′ − random′ at T_15 | 0.0113 [0.0049, 0.0332] | 0.0113 [0.0044, 0.0335] | 0.0113 [0.0043, 0.0340] | none |
| M1 by tercile | 0.048, 0.011, 0.004 | same | n/a | none |
| M2 difference; overlap | 0.0526; no | 0.0526; no | 0.0582; no | the recount (it carries the T_15 null error) |
| M2 difference, joint bootstrap over pairs (new) | [0.022, 0.077]; 53% of draws under 0.05 | not computed | not computed | n/a |
| M2 difference under other median conventions (new) | midpoint 0.0562; upper 0.0598 | n/a | n/a | the outcome holds under all three |
| R2c cross′ − foreign′; cross′ − R_J′ | 0.0875 [0.0656, 0.1226]; 0.1019 [0.0799, 0.1383] | 0.0875; 0.1019 | same | none |
| R3c joint; rise of the cases; rise of the halves | −0.0038 [−0.0386, 0.0299]; 0.0611; 0.0649 | −0.0038; 0.061; 0.065 | −0.0038 | none |
| S1 fresh s′; null′ p95; S3 primary s′ | 0.12 [0.08, 0.16]; 0.06; 0.12 [0.08, 0.14] | same | same | none |
| S2 position; ceiling′ s over 169 reads; by label | 0.316; 0.38; related 0.17 (46), unrelated 0.08 (45) | same | n/a | none |
| gate L primary: ρ_a(O*), ρ_ω(O*), ρ_P | 1.2932 [1.2042, 1.4684]; 0.9424 [0.9160, 1.0027]; 0.9536 [0.8545, 1.1093] | 1.2932; 0.9424; 0.9536 | same | none |
| gate L fresh: ρ_a(O*), ρ_ω(O*), ρ_P | 1.2323; 0.9219; 0.8622 | same | same | none |
| r_a; r_ω; ρ_g; ρ_u (primary) | 0.9393; 0.9749; 1.0005; 1.0046 | n/a (not read) | same | none |
| ρ_a(J); ρ_ω(J) (primary) | 1.2178 [1.1436, 1.3515]; 0.9298 | 1.2178; 0.9298 (`reported.part_a`) | n/a | none |
| ρ_P percentiles 10/50/90; count under 0.5 | 0.41 / 0.95 / 2.61; 22 of 149 (fresh 0.47 / 0.86 / 2.42; 12 of 91) | n/a | n/a | n/a |

Every point estimate the verdict prints matches my independent code. The one exception is the shuffled T_15 p95, a failing-input value off by 0.0050; it is the verdict's own floating-point tie (item 11). The recount's T_15 null point is the value off by more than 0.005.

New exploratory reads (this review; no rule attaches) that items 6 and S1 to S3 rely on:

| quantity (primary; fresh) | value |
|---|---|
| ρ_P(O*): the pole on the old region, mean at t_b−1 over mean at t_b | 1.27 [1.14, 1.51]; 1.22 |
| ρ_P / ρ_P(O*): the new region against the old one | 0.77 [0.72, 0.85]; 0.74 [0.70, 0.80] |
| cases with ρ_P / ρ_P(O*) under 0.5 | 25 of 149; 18 of 91 |
| mean a_P on J over mean a_P on O*: at t_b−1, then at t_b | 0.57 → 0.75; 0.52 → 0.72 |
| share of cases where J rises against O* | 0.76; 0.78 |
| births at T_8 to T_10 (40 primary): ρ_P; ρ_P(O*); ratio | 2.42; 2.78; 0.85 |
| births at T_12 to T_13 (76 primary): ρ_P; ρ_P(O*); ratio | 0.76; 0.97; 0.71 |
| inverse-RMS scale s_l of the upstream layers, t_b−1 over t_b | 0.66 overall; 0.27 to 0.42 for births at T_8 to T_10 |
| median \|ā\| over the 341,248 upstream neurons, T_5 → T_15 | 1.48, 1.18, 0.68, 0.25, 0.063, 0.022, 0.012, 0.0085, 0.0067, 0.0030 |
| B_t cut over the median \|ā\| | 17 (T_5) up to 81 (T_15) |

Before and after the exclusion, like for like (full sides, inverted CDF, tercile-weighted). Sources are `sniper/S3.json` planted_pairs I_full and `amend2/verdict2.json` by_tercile.

| quantity | before | after |
|---|---|---|
| T_15 null | 0.163 (0.177 with midpoint medians) | 0.065 (0.068 with midpoint medians) |
| T_15 null p95 | 0.468 | 0.376 |
| T_15 − birth null gap | 0.132 | 0.053 (60% removed) |
| gap by tercile 0 / 1 / 2 | 0.043 / 0.205 / 0.149 | 0.035 / 0.062 / 0.060 |
| foreign − random at T_15, median over 149 live cases | 0.039 (foreign 0.077, random 0.021) | 0.011 |
| cross fall at T_15, all live cases | 0.182 | 0.126 |

## 2. Exclusion

At every load I rebuilt B_t from `abar.npz` as the top round(1% × 31 × 11,008) = 3,412 values of |ā| over the first 31 rows. One tie sits at the cut. My members equal `high_background.json`'s members at every load, and so does the cut.

I then scanned every set of every `falls/*.npz` (set_layer and set_neuron, l ≥ 0) and every D of every `prebirth/*.npz`:
- 2,671 files and 5,867 non-empty sets, 293,350 members in all;
- **0 members in B_t**;
- **0 `set_in_B` and `D_in_B` flags True**.

Per load: t05 400 members; t06 16,000; t07 17,300; t08 20,900; t09 26,000; t10 28,250; t11 36,100; t12 45,950; t13 38,050; t15 64,400.

Layer placement at T_15: layer 30 holds 1,575 members and layer 29 holds 823. Layers 0 to 18 hold at most 3 each, 22 in all. The verdict's and the review's exclusion claims hold.

## 3. Samples opened

These are `samples/arms.jsonl` at T_12 (the birth load) and T_15, for case `L04N10274+__c2`, ceiling `L04N10274+__c0_ceiling_side2` and planted pair `PL05_00__planted`. Every arm's first context is real corpus text ending at the marked token, and its a_P before and after equal the npz to 1e-5. No top ablated driver is in that load's B_t.
- Case, marked token ` deton` ("...the danger of your security being deton").
  - T_12: a_P −0.0185. This context has a_P ≤ 0, so it is outside the fall, which reads 9 of 10 contexts. own′ moves it to −0.0314 and cross′ to −0.0233.
  - T_15: a_P 0.234 → 0.139 under own′ and → 0.218 under cross′. Top own′ drivers (3, 8617), (3, 8421), (3, 8801).
- Ceiling, marked token `osis` ("...Cialis Dosis").
  - T_12: 1.345 → 0.812 (own′) and → 1.000 (cross′).
  - T_15: 0.358 → 0.157 and → 0.193.
  - Top driver (1, 32) at both loads.
- Planted pair, marked token `apping` ("...forms a self-mapping").
  - T_12: 1.991 → 1.641 (own′), → 1.915 (cross′), → 1.967 (random′).
  - T_15: 1.806 → 0.778 / 1.726 / 1.760.
- The journal's opened samples check out against the bank: `L07N2194+:c0` I′ 0.873, `arts`, 0.581 → 0.063 / 0.106; `L05N6854+:c0` I′ −0.065, `future`, 24.05 → 4.89 / 24.80; `L04N3542-:c2` ρ_P 0.555, ρ_a(J) 1.35, ρ_a(O*) 1.87.

## 4. Items

Each item gives the file, the line, the quoted sentence or number, and the fix. **M** = must fix before the result is closed; **S** = should fix; **m** = minor. Line numbers are in the current HEAD (`d9116d927`).

### Must fix

**1 (M). The frozen R1 was not a final-checkpoint comparison, and the unexcluded final-checkpoint comparison was already readable and did not overlap.**
- What the artifacts show:
  - `primary/verdict.json → rules.R1` compares the birth median I 0.226 [0.170, 0.308] with the T_15 null 0.174 [0.117, 0.221]: overlap, refuted.
  - Unexcluded I at T_15 is 0.375 [0.303, 0.446] (`verdict_birth.json → reported.I_beside_I_prime`). Its interval does not overlap [0.117, 0.221].
  - The unexcluded T_15 room was 0.329 in the first pre-registration's gate (Result 6, m_r 0.102). Fig 2's own label gives 0.26 with the 129 T_15 ceilings.
  - "SPEC2 F7" says nothing about T_15 room. `REVIEW_amend2.md` F7 is process items.
- Contradicted sentences:
  - `results/RESULTS.md` L93: "without the exclusion the same cases read 0.375 [0.303, 0.446] against 0.174 [0.117, 0.221], which the first pre-registration's rule R1 refuted and which SPEC2 left unread at T_15 for want of room".
  - `results/REVIEW_birth.md` L43: "over the 0.200 line that the unexcluded instrument did not clear (SPEC2 F7 left T_15 unread; the frozen R1 at T_15 was refuted against the inflated null)".
  - `NOTE_high_background.md` L9: "The first pre-registration's refutation at the final checkpoint".
  - `NEXT.md` L23: "readable for the first time".
  - `POST_full.md` L69: "clear of the null for the first time at that checkpoint".
  - `JOURNAL.md` L2002: "(the frozen R1 at T_15 was refuted against the unexcluded null, 0.375 against 0.174 [0.117, 0.221] with overlapping intervals)". These intervals do not overlap.
- Fix: say that R1 compared the birth median with the final-checkpoint null. Say that the unexcluded final-checkpoint comparison already lay above its null (0.375 against 0.174, room 0.33). R1c15 then repeats that answer with the exclusion (0.294 against 0.065); it does not reverse a refutation. Delete "for the first time" everywhere. Add the journal correction as a new dated entry; do not edit the old one.

**2 (M). The Decision misreads Part A's outcome and the fresh set's role.**
- `RESULTS.md` L100: "Part A: not separated by the frozen rule". "Not separated" is an L1 outcome, and L1 was not read. Under §1 the outcome is "Instrument artifact" (gate L failed).
- The same line uses the "not separated" row of §6 but swaps its next step. §6 says "before a larger fresh set"; the text says "before an activation-based dating".
- Fix: "Part A: instrument artifact (gate L failed); L1 not read; no §6 row applies. The activation-based dating is the coordinator's next step, not a §6 consequence."
- `RESULTS.md` L100: "Results 25 and 26 extend them ... (a re-analysis for the 150 cases, confirmatory for the 93)". Results 25 and 26 are on the primary cases only. The fresh I′ has no rule (§3.3: "I′ is reported but no rule attaches"), and no fresh case was read at T_15. Fix: "a re-analysis of the 150 seen cases; the 93 fresh cases carry S1 only."
- `NEXT.md` L29: "the 93 fresh cases already carried the confirmatory weight for the overlap and the birth ratio". Fix: "for the overlap (S1); their birth ratio is reported without a rule."

**3 (M). The foreign-control number before the exclusion is wrong, and so is the control's name.**
- `NOTE_high_background.md` L7: "A foreign neuron's drivers lower the pole by about 0.08 more than activity-matched neurons with them".
- The primary bank at T_15 gives median foreign − random 0.039 over 149 live cases. The difference of medians is 0.077 − 0.021 = 0.056. The 0.08 is the foreign fall itself (0.076; `primary/verdict.json → loads.t15.medians.foreign`).
- M1's comparison set is random′, matched by background mean. It is not the activity-matched R_J.
- Same error in `JOURNAL.md` L2008: "the foreign control from about 0.08 to 0.029 − 0.012 = 0.017 above random′". That sentence also mixes a difference of medians with M1's median of differences (0.011).
- Fix: "by 0.039 more than mean-matched random neurons with them, 0.011 [0.004, 0.033] without."

**4 (M). The cross fall before the exclusion is a subset value.**
- `REVIEW_birth.md` L41: "the T_15 cross fall 0.203 → 0.126".
- 0.203 is the cross fall of the 108 cases whose cross set held a high-background neuron (`review4/hub_split.out` L8). Over all live cases it is 0.182 (`primary/verdict.json → loads.t15.medians.cross` 0.1818).
- Fix: "0.182 → 0.126."

**5 (M). The drivers' activity is not within a tenth of its birth value.**
- `POST_full.md` L73: "The drivers' activity and the alignment are also within a tenth of their birth values."
- ρ_a(J) is 1.22 [1.14, 1.35] on the primary cases and 1.16 on the fresh (`reported.part_a.*.rho_a_J`). Only the ratio to the old region's drivers, r_a 0.94, is within a tenth.
- Fix: "The new task's drivers are 1.2 times as active one checkpoint earlier, about as much as the old task's (1.3); the alignment is 0.93 of its birth value."

**6 (M). The Part A reading is stated as fact and leaves out the relative gain.**
- Sentences:
  - "a birth ... is a change of rank inside a shrinking activation scale, not a new response" (`REVIEW_birth.md` L39; `RESULTS.md` L100; `JOURNAL.md` L2006; `NEXT.md` L26).
  - "found no event" (`POST.md` L55; `NEXT.md` L23; REVIEW F1 title).
  - "a birth here is a change of rank among its passages" (`POST.md` L55).
  - "a birth is a change of rank among the neuron's top passages inside a shrinking scale, not a new response" (`POST_full.md` L73).
- Against the old region read over the same interval, the new region gains:
  - ρ_P / ρ_P(O*) is 0.77 [0.72, 0.85] (primary) and 0.74 [0.70, 0.80] (fresh);
  - J's mean activation rises from 0.57 to 0.75 of O*'s;
  - J rises against O* in 76% of the primary cases;
  - 25 of 149 cases have the relative ratio under 0.5.
- So the response exists before the birth, and at the birth it gains about a third against the old region. The section headed "Scientific reading" below gives the details.
- Fix: label the reading as exploratory, and replace it with "the new region's response already exists one checkpoint earlier, at about 0.57 of the old region's level, and rises to 0.75 of it at birth (exploratory, this review)".
- `POST_full.md` L73 also misdescribes the gate: "The pre-registered gate required the neuron's output on the new task to be under half its birth value". The gate required the old region's ratios to lie in [0.5, 2.0], and they did. The neuron's own ratio was the input that had to fail the gate, and it did not. Fix the sentence to say that.

**7 (M). An untested mechanism is stated as fact.**
- `POST_full.md` L69: "Holding one at its average output lowers almost any later neuron, whatever its drivers are."
- `NOTE_high_background.md` L7: "Mean-replacing them lowers almost any downstream neuron's activation".
- `POST.md` L31: "A later pre-registration found that the 1% ... lower almost any later neuron when held at their average."
- No arm held B_t members alone. The falls drop when the sets are re-ranked without them, and re-ranking also changes the other members. The strong form, H_hub, was refuted.
- `REVIEW_birth.md` L41, "their mean replacement moves the pole anyway", has the same problem.
- Fix: "Sets that contain them fall more; with them excluded from every set, the null and the foreign control fall." In POST.md, "found" → "an exploratory look suggested; a later pre-registration excluded them".

**8 (M). The per-tercile M2 outcomes are misread.**
- `RESULTS.md` L94: "the upper two a remainder (0.089 against 0.026; 0.067 against 0.007)".
- `NOTE_high_background.md` L11: "the lowest third reads one null, the upper two read a remainder".
- The rule's per-tercile outputs are "one null", "neither", "neither" (`reported.per_tercile`); REVIEW F2 has this right.
- Tercile 0 is also where the exclusion acts least. Its T_15 null moves by −0.001 per pair, and its T_15 − birth gap was already 0.043 before the exclusion (journal 00:50 CST also says the exclusion changes little below L 11). So "the lowest third reads one null" is not evidence for the exclusion.
- Fix: "per tercile one null, neither, neither; where the exclusion acts (terciles 1 and 2) it removes 70% and 60% of the gap, leaving 0.062 and 0.060".

**9 (M). A citation with no read record.**
- `NEXT.md` L28 and `REVIEW_birth.md` L55 cite "Takehi, Teoh, Zhang and Khattab (MIT CSAIL, 'Weight-Space Programming', 2026-11-02)".
- No literature file or journal entry records reading it, and my web search found no such paper.
- CLAUDE.md, Provenance 6: never quote a citation whose full text was not read for the claim. Fix: remove it, or bank a read record with the quoted passage.

**10 (M). The rental's timing and its cause are misstated.**
- `metrics.json` timing_s gives a units sum of **76.6 min**, not 65. Downloads ran **3.0 to 15.5 min** per checkpoint, not 6 to 15. Six of ten loads took under 6 min.
- Compute alone, 77 min, is about 5× the price rule's compute term (28 × 93.6/165 ≈ 16 min). So "the host, not the compute" is wrong: both terms missed by about 5×.
- Contradicted sentences:
  - `RESULTS.md` L98: "(the host's downloads, 6 to 15 minutes per checkpoint; compute 65 minutes)";
  - `REVIEW_birth.md` L9: "6 to 15 minutes per checkpoint ... the ten loads' units sum to 65 minutes";
  - `REVIEW_birth.md` L47: "the host, not the compute";
  - `POST_full.md` L75: "because the host downloaded each checkpoint in 6 to 15 minutes";
  - `JOURNAL.md` L1998: "not compute (the ten loads' units sum to about 65 minutes)".
  - The operations README carries the same 65.
- Fix all of them from `metrics.json`.

**11 (M). The recount difference is misexplained, and the agreement claim is wrong.**
- The T_15 null′ point is not "a weighting choice" (`REVIEW_birth.md` L5, L35) or "a different handling of the tercile weighting" (`JOURNAL.md` L2004). Both scripts weight pairs equally within a tercile.
- At one load the half-weight cumulative sum ties exactly. The recount's float cumulative sum of 1/20 weights picks the 11th of 20 pairs in tercile 1 (0.1053) instead of the 10th (0.0887). Exact inverted CDF gives the verdict's 0.0646.
- The same float tie hits the verdict's shuffled T_15 p95: float 0.9772, exact 0.9721. Room-c15's failing input is therefore −0.3053 in the verdict and −0.3003 exactly.
- "every point estimate to 1e-4 except the T_15 null′'s point" misses that second exception. "intervals within 0.006" is false: the ρ_a(O*) upper ends differ by 0.011 (primary) and 0.023 (fresh).
- `JOURNAL.md` L2004 lists the recount's null′ as "0.0646", then says it is 0.0701.
- Fix: state the float-tie cause, list both exceptions, correct the interval sentence, and add a dated journal correction.

### Should fix

**12 (S). "Refuted by 0.003" needs the remainder's own interval.** M2's difference is a point estimate; its joint bootstrap interval is [0.022, 0.077], and 53% of draws fall under 0.05. The outcome holds under the midpoint and upper median conventions (0.056, 0.060). The interval excludes 0, so "not all" is supported, but whether the remainder exceeds the line is close to a coin flip. Affected: `RESULTS.md` L94, `NOTE_high_background.md` L3 and L11, `REVIEW_birth.md` L5 and L41, `POST_full.md` L69, `NEXT.md` L23. Add "remainder 0.053 [0.022, 0.077]; the exclusion removes 60% of the 0.132 gap".

**13 (S). The before and after nulls use different constructions.**
- Before is 0.174 [0.117, 0.221]: count-matched, np.median, from `S3.json`. Its p95 0.459 is pooled and unweighted. After is full sides with an inverted-CDF weighted quantile.
- Like for like, the null falls 0.163 → 0.065 (or 0.177 → 0.068 with midpoint medians), the p95 falls 0.468 → 0.376, and the inflation is 0.10, not "about 0.11".
- Affected: `POST.md` L31; `POST_full.md` L69; `NOTE_high_background.md` L7 and L9; `REVIEW_birth.md` L41 and L43; `RESULTS.md` L93; fig 2.
- Fix: use the like-for-like numbers, or name both constructions.

**14 (S). The prediction table hides the misses on H_hub.**
- §15 predicted M1 "inside the band" and M2 "one null": the author predicted H_hub would hold. M1 read neither and M2 read a remainder.
- "Twelve of fourteen §5 rows landed" (`RESULTS.md` L98; `REVIEW_birth.md` L47) is true under §5's refuted-if column. But listing "M1 0.02 → 0.011" as landed, with no word on §15, invites the wrong reading.
- Three observed points also lie outside their predicted intervals and land only on the wide refuted-if bands: fresh I′ 0.257 against [0.10, 0.25], and ρ_a(O*) 1.29 and 1.23 against [0.8, 1.2].
- Fix: add one sentence on each.

**15 (S). A §6 consequence is read without its condition.**
- `REVIEW_birth.md` L43: "So R1's refutation under the first pre-registration is explained in part".
- §6 attaches "R1's refutation is explained" to "H_hub not refuted". H_hub was refuted.
- The main cause of R1's refutation is the checkpoint mismatch that R1b already resolved (item 1).
- Fix: label it as exploratory, and give the mismatch first.

**16 (S). The gate L failing-input run is misdescribed.**
- `REVIEW_birth.md` L35: "`--failing-input gate_L` fails gate L (ρ_P 0.95 and 0.86 over 0.5)".
- In `failing_input_gate_L/verdict_birth.json` the band check passes on ρ_P (pass True, failing_input_failed False). The exit is 1 only because the gate was already not ok.
- Fix: "the band passes on ρ_P, confirming that gate L cannot fail on its failing input." The journal's "trivially" is closer.

**17 (S). Fig 1 (`birth/figures/fig1_part_a.png`) invites an L1 reading.**
- The quadrants carry hypothesis labels ("both present (H_gate if the gate is down)"), but L1 was not read.
- The legend says "fresh case (confirmatory)", but Part A is an instrument artifact.
- The figure does not show ρ_P, the quantity that failed the gate.
- Fix: stamp "gate L failed (ρ_P 0.95 / 0.86 not under 0.5); L1 not read; regions are the frozen rule's, not outcomes", drop "confirmatory", and add a ρ_P panel by birth load.

**18 (S). Fig 2 (`fig2_hub.png`) has misplaced labels and mixed constructions.**
- Each interval label sits to the left of its point (`figures_birth.py`: x − 0.36, ha right). So "0.21 [0.16, 0.29]" overlaps the unexcluded birth column, and "0.29 [0.23, 0.35]" sits beside the unexcluded T_15 point. "0.23 [0.17, 0.31]" is clipped at the left edge.
- The unexcluded T_15 null is count-matched, and its p95 is pooled (item 13).
- Its own label "room 0.26" contradicts REVIEW F3's "did not clear" (item 1).
- Fix the label placement, use full sides, and regenerate.

**19 (S). The identity context range is wrong.**
- `RESULTS.md` L91, `REVIEW_birth.md` L35 and `JOURNAL.md` L2000 say "identity exactly 0 on 1,397 to 3,697 contexts". The identity counts are 1,403 to 3,697; 1,397 is the T_6 failing-input count.
- The journal's "own′ input over 1e-3 on all but one" holds only at T_10 and T_15. At T_6, 6 of 1,403 contexts are not over.

**20 (S). The step gap is wrong for T_12 births.**
- `RESULTS.md` L102: "for births at T_12 and T_13 it is 240,000 steps earlier".
- From the grid in `birth_items.json → sources.grid`: T_11→T_12 is 140,000 steps, and T_12→T_13 is 240,000.

**21 (S). The NEXT estimate and refuting observation do not hold up.**
- `NEXT.md` L26: "about 5,000 captures per load, 16 loads, under 0.3 GPU-h". This contradicts the measured rates: 16 downloads at this run's fastest, 3.0 min, already take 0.8 h. The run's 123,500 forwards took 77 min of units.
- "a median activation ratio near 1" has no number. Fix: give the threshold, and estimate from the measured timing.

**22 (S). Result 26 is not labelled as a re-analysis.**
- `RESULTS.md` L93 does not say so in its own sentence. SPEC4's disclosure requires the label "wherever it is reported".
- "the same-neuron dependence" is undefined. Fix: "(re-analysis of the 150 seen cases)", and "the new region's dependence on the old region's drivers".

**23 (S). The NOTE overstates the absence of the published neurons.**
- `NOTE_high_background.md` L5: "They are not the published early-layer super-activation neurons ..., which ... do not reach the top of ā here".
- Journal 00:50 CST gives two explanations: the model may lack them, or ā over 200 random non-first positions does not see them. Frozen SPEC4 §12.1 said the extreme top is the published object.
- Fix: state both possibilities.

### Minor

**24 (m).** `RESULTS.md` L96: "91 live fresh cases on 59 new neurons". The live cases sit on 58 neurons.

**25 (m).** `POST_full.md` L69 and L73 use the set sizes for the live counts:
- "on the 150 cases" is 149 live at birth;
- "0.95 on the 150 cases and 0.86 on the new ones" is 149 and 91 live.

**26 (m).** `POST_full.md` L69 has two loose phrasings.
- "a hundred times the typical one": the cut is 81× the median at T_15 and 17 to 56× at the earlier loads.
- "The rise over training stays equal to the rise between two halves" should read "is not distinguishable from (difference −0.004 [−0.039, 0.030])".

**27 (m).** `POST.md` L31: "They sit in the control sets." They sit in every set, including 6.1% of the own and cross members. Fix: "They sit in every set, drivers and controls."

**28 (m).** `POST.md` L27 gives s′ (high-background neurons excluded) before the exclusion is introduced at L31. Say "with the high-background neurons below set aside", or move the paragraph.

**29 (m).** `RESULTS.md` L97 title, "gate L's failing input cannot fail": on this bank it "did not fail". "Already there" is a reading (item 6). L97 also gives "ρ_u 1.00", but the fresh value is 0.90 [0.85, 0.97].

**30 (m).** `REVIEW_birth.md` L39: "0.68 to 0.78 at T_12 and T_13" mixes the two sets. The primary values are 0.75 to 0.78; the fresh values are 0.68 to 0.78. "2.2 to 2.7" is the primary set only; the fresh set gives 1.6 to 2.4.

**31 (m).** `JOURNAL.md` L2006: "overlaps the old region's drivers by 0.08, as at birth (s′ 0.12)". 0.08 is not 0.12. Say "below the birth value 0.12".

**32 (m).** `NOTE_high_background.md` L7: "so they are not on the pole's direct path". A median of 3% with a 90th percentile of 12% is little, not none. Say "carry little of the pole's direct attribution".

**33 (m).** `POST_full.md` L79 compares a birth-checkpoint share (unrelated cases 0.10) with a final-checkpoint null (0.01), a checkpoint mismatch. "the choice of the next study is open" is stale now that NEXT.md orders three steps. The L3 source list omits `SPEC4_birth.md`.

**34 (m).** `POST.md` L55 counts tests ambiguously: "Eliwat's ... is the first input-side test. Two later tests ... A fourth". This mixes an external study into the count of this study's own tests. Fix: "This study's three later tests: ...".

**35 (m). Undefined terms and figurative words in POST.md.**
- "pole" (L55, never defined in POST.md);
- "generic" (L31);
- "remainder" (L31; say "the final-checkpoint null still exceeds the birth null by 0.05");
- "input-side test" (L55);
- "event" (L55);
- "live" (used at L5, never stated as "not set aside");
- "bootstrap resamples" (L13; resampled over what — neurons).

**36 (m). Undefined terms and figurative words in POST_full.md's new section.**
- "generic term" (L69, defined nowhere in POST_full);
- "beat" (L69; say "lower the response more than");
- "clear of" (L69);
- "foreign" (L69; first named only in the heads section);
- "weight-space alignment" (L73; define it as the product of the neuron's input weights with each driver's output weights through the norm gain);
- "the dating" (L73);
- "grid checkpoint" (L73);
- "what arrives first" (L73);
- "scale" (L73).

**37 (m). Sentences over 30 words** (full list in `longsent.out`):
- `POST.md`: 2, both in the figure caption at L59 (34 and 35 words). Body text: none.
- `POST_full.md` new sections: 2, both in the caption at L83 (39 and 66 words). Body text: none.
- `NOTE_high_background.md`: 9 (L3 48w; L5 50w and 31w; L7 52w; L9 42w; L11 35w and 33w; L13 38w; L15 40w).
- `NEXT.md` After SPEC4: 5 (L23 104w; L26 38w; L27 31w; L28 56w and 41w).
- `RESULTS.md` L87–102: 11 (L91 118w; L92 51w; L93 82w; L94 88w; L95 46w; L96 116w; L97 168w; L98 83w; L100 49w, 31w and 32w).
- `REVIEW_birth.md`: 26.
- POST.md body is 899 words by the count that excludes headings, the draft note, the table, the caption and the reference line. That is under 900 with a margin of 1, so every fix above must trade words.

## 5. Scientific reading

**"A birth under UNITE's dating is a change of rank inside a shrinking activation scale, not a new response."** Half supported.

What is supported:
- The early-birth ρ_P > 1 is explained by the global shrinkage.
  - For the 40 primary births at T_8 to T_10, ρ_P is 2.42 and the old region's ratio over the same interval is 2.78, so the new region against the old is 0.85.
  - Upstream median |ā| falls about 500-fold over the grid, and 2.8 to 3.9-fold between the checkpoints before those births.
  - log ρ_P correlates with log ρ_P(O*) at 0.65 across cases.
- The shrinkage is of pre-norm MLP activations. The post-feedforward norm's inverse RMS grows to compensate (s_l ratio 0.27 to 0.42 at those births). So an absolute ratio such as ρ_P is scale-dependent, while the dating is a within-checkpoint rank. The gate's premise was ill-posed, and the gate's failure is the right verdict. A relative failing input (median 0.77) would not have failed either.
- 22 of 149 cases have ρ_P under 0.5 (12 of 91 fresh). 20 of those 22 are births at T_12 to T_13, where the steps between checkpoints are largest.

What is not supported:
- "Not a new response" is too strong. Against the old region, the new region gains about a third at the birth checkpoint: ρ_P / ρ_P(O*) is 0.77 [0.72, 0.85], J/O* rises from 0.57 to 0.75, and J rises against O* in 76% of the cases.
- The response pre-exists at about half the old region's level and grows relative to it.

What I would write: "At this grid the pole already responds to the new region one checkpoint before its birth, at about 0.57 of its response to the old region; at birth that rises to 0.75. The absolute ratio (0.95) moves with the whole layer's activation scale, which the post-feedforward norm divides out, so the frozen gate could not register the relative gain. Exploratory."

**"Most but not all of the generic term" for M1 neither and M2 difference 0.053.** The words are right; the support is not the stated one.
- Like for like, the exclusion removes 60% of the final-checkpoint − birth null gap (0.132 → 0.053). The remainder's joint interval [0.022, 0.077] excludes 0, so "not all" holds. M1's interval [0.004, 0.033] is also above 0.
- The 0.05 line sits inside the remainder's interval: 53% of draws fall under it. "Refuted by 0.003" should be reported as the frozen rule's point outcome, with the interval beside it.
- The per-tercile "lowest third one null" is not evidence, because the exclusion barely acts there (item 8).
- I would lead with "the exclusion removes 60% of the gap; 0.053 [0.022, 0.077] remains".

**R1c15 "not refuted".**
- It is legitimate as a frozen rule, but it is a re-analysis of 150 seen cases, under predictions the author set after the exploratory hub split.
- It is not new as an answer. Without the exclusion, the same comparison already lay above its null with no overlap (0.375 [0.303, 0.446] against 0.174 [0.117, 0.221]) and had room (0.33 in the first gate, 0.26 with the 129 T_15 ceilings).
- What R1c15 adds is the size of the separation with a cleaner null (0.294 against 0.065).
- Label it "pre-registered re-analysis; same answer as the unexcluded comparison". Remove every claim that it reverses R1 or is readable for the first time (item 1).

Sources for item 9's search: [arXiv 2603.10090, A Survey of Weight Space Learning](https://arxiv.org/abs/2603.10090) and [Weighted Programming, arXiv 2202.07577](https://arxiv.org/pdf/2202.07577) were the nearest hits; neither is the cited paper.
