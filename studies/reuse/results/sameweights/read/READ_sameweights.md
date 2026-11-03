# SPEC9 (SAMEWEIGHTS): the different-model read

Reader: Claude Opus 5.5, a different model from the coordinator (Fable 5.1) and from the builder's session. Read-only on the bank and on every write-up; new files only in this directory; no model run, no download, no git. One file outside the worktree was read, read-only: the harvest corpus's `doc_offsets.npy`, which the verdict also reads, for the shared-document checks.

**Answer.** The frozen reading reproduces exactly and every gate is a real test (W2f 0.133 [0.093, 0.167] at seed 0; 0.133 [0.090, 0.160] at seed 2). But "the overlap is specific to the two clusters" holds only against contexts on which the pole is silent. The bank already holds the pole's other clusters, read on the same pole at matched activation. D′(J) overlaps them as much as it overlaps D′(O*): d = s_O − s_third is 0.000 [−0.020, 0.030] over 108 live cases on 46 neurons (exploratory).

## 1. Recount (task A)

Scripts `read_recount.py` (outputs `read_recount_seed{0,1,2}.json`). My own code reads the npz, the items, SPEC4's live flags and SPEC6's local T_15 sets. It rebuilds B_t from `abar.npz` and every D′ from the top-200 bank, and bootstraps over neurons (the pole without its sign; 2,000 draws; 95% percentile).

| quantity (live cases) | verdict, seed 0 | Fable recount, seed 1 | this read, seed 2 |
|---|---|---|---|
| s_O primary | 0.140 [0.110, 0.180] | 0.140 [0.120, 0.180] | 0.140 [0.110, 0.180] |
| s_O fresh | 0.160 [0.120, 0.180] | 0.160 [0.110, 0.180] | 0.160 [0.110, 0.180] |
| s_swap primary | 0.013 [0.013, 0.020] | 0.013 [0.013, 0.020] | 0.013 [0.013, 0.020] |
| s_swap fresh | 0.013 [0.007, 0.013] | 0.013 [0.007, 0.013] | 0.013 [0.007, 0.013] |
| d primary (W2) | 0.127 [0.093, 0.153] | 0.127 [0.100, 0.157] | 0.127 [0.097, 0.153] |
| d fresh (W2f, decides) | 0.133 [0.093, 0.167] | 0.133 [0.093, 0.160] | 0.133 [0.090, 0.160] |
| share s_O > s_swap, primary | 0.866 [0.806, 0.921] | 0.866 (no interval) | 0.866 [0.808, 0.923] |
| share s_O > s_swap, fresh | 0.934 [0.875, 0.979] | 0.934 (no interval) | 0.934 [0.875, 0.980] |
| D′(O*) against the swaps, primary; fresh | 0.013 [0.007, 0.013]; 0.007 [0.007, 0.013] | 0.013; 0.007 (medians) | 0.013 [0.007, 0.013]; 0.007 [0.007, 0.013] |
| per-swap medians, primary; fresh | 0.020, 0.000, 0.000; 0.000 ×3 | same | same |
| restricted read (§8), primary | 0.310 [0.160, 0.460]; 2 cases, 2 of 447 swaps | 0.310 [0.160, 0.460], n 2 | same |
| restricted read (§8), fresh | −0.060 [−0.060, −0.060]; 1 case, 1 of 273 swaps | same | same |
| known number, J; O* | 1.000; 1.000 | 1.000; 1.000 | 1.000; 1.000 (minimum 1.000 in both) |
| halves median; room | 0.380; 0.320 | 0.380; 0.320 | 0.380; 0.320 |

- My bootstrap run at seed 0 reproduces every verdict number above to three decimals. That checks my implementation against theirs.
- Point values agree in all three. Interval ends move with the seed by at most 0.010 (s_O fresh lower end).
- Live: 149 primary on 103 neurons, 91 fresh on 58 neurons, as the verdict says. The pole's mean a_P on J is positive in 243 of 243 cases.
- Means, not registered: d 0.153 primary and 0.152 fresh.

## 2. Corrections (task D)

Each item gives the location, the sentence, what is wrong, and the corrected text or number.

1. **RESULTS Result 51, title.** "a pole's two clusters share their drivers far beyond what other neurons' contexts read through the same pole share with either." The numbers are right, but the sentence leaves out the condition that decides the reading. On those contexts the pole is silent: its mean a_P is under a tenth of its J value in 726 of 729 swapped sets, with a median ratio of 0.0004. Corrected: "...share with either on contexts where the pole is silent (s_swap 0.013)". It should also carry the exploratory result: the pole's other clusters share 0.125 [0.090, 0.180] with D′(J), against s_O 0.140 on the same 108 cases (§5).
2. **RESULTS Result 51.** "All six §7 rows landed." This is true only in the sense of "not refuted". Four of the six observed points fall outside their predicted intervals:
   - d primary 0.127, above [0.06, 0.12];
   - d fresh 0.133, above [0.05, 0.13];
   - share 0.934, above [0.70, 0.88];
   - GPU hours 0.140 of job wall time, below [0.15, 0.45]. The instance's 0.17 h is inside.

   Corrected: "No §7 row was refuted; d on both sets and the share are above their predicted intervals."
3. **RESULTS Result 52.** "does not refute 'any two sets the pole fires on share drivers alike'; the latter needs same-pole contexts outside both clusters on which the pole is active (NEXT item 9)". The bank already holds such sets for 108 of the 240 live cases. They are the pole's other clusters (the J or O* of another case on the same pole), with the pole's mean activation at 0.71 to 1.32 of its J value (median 1.00). On them the sharper form is not refuted, and specificity is not separated: d_third 0.000 [−0.020, 0.030] at seed 2, [−0.020, 0.020] at seed 0. Corrected: report this read as exploratory, and say the banked same-pole sets read against specificity.
4. **RESULTS Result 52.** "their driver ranking is a ranking of near-silence". This is imprecise. The off-pole ranking is not noise-like: all 50 scores are positive, and the 50th is 0.22 of the first (0.10 on J). It is computed in a different coefficient regime.
   - On J and O* the pole's g is positive at every context (median 1.77; |c_u/c_g| about 1.1).
   - D′(swap) members lean to the pole's up-projection loadings: median layer-normalised log(|G·d|/|U·d|) −0.22, against +0.18 for D′(J). It is lower than J's in 73% of primary cases.
   - That is what c_u = silu(g), c_g = silu′(g)·u give when g < 0. The swaps' g and u are not banked.

   Corrected: "the swapped sets are ranked with the pole off, where the attribution weighs its gate and up loadings differently; the null changes the coefficients of the ranking as well as the contexts."
5. **RESULTS Decision.** "the shared drivers are not a property of the pole's weights read on arbitrary contexts." This is overstated. The contexts were not arbitrary; they were contexts on which the pole is silent. Corrected: "...read on contexts where the pole is silent."
6. **RESULTS Decision.** "S1 stands as a claim about the two clusters ... The post's overlap paragraph keeps its wording". The frozen rule still decides the headline (H_weights refuted as registered). But on activation-matched same-pole clusters the overlap is the same (item 3), so S1 is supported as "a pole's clusters share drivers", not as a relation of the new cluster to the old one. `POST_full.md` line 97 ("A neuron's newer task runs partly through the older task's inputs") is not supported in that form. On these 108 cases the newer task shares as many drivers with the neuron's other tasks (0.125; fresh 0.150) as with the older one (0.140; fresh 0.130). Corrected: the post states the overlap as shared among the neuron's tasks, the older one no more than others (exploratory), with the silent-context null as the registered result.
7. **RESULTS Limits.** "the swapped contexts are other poles' top contexts". Precisely, they are other cases' J contexts: the other pole's newer cluster, 6 to 12 marked tokens (median 11). The Limits also leave out the limit that matters most: the banked same-pole clusters do not separate from O* (item 3).
8. **RESULTS Result 50.** "(failing input: a same-neuron swap fails for all 243 cases)". In 107 of the 243 cases the neuron has no other case. There the substitute is the case itself, which the gate flags as "the case itself". Corrected: "a same-neuron swap (136 cases) or the case itself (107) fails for all 243".
9. **REVIEW F1.** "the halves' ceiling (0.38) and the two-neuron null are reproduced from the same bank". This is wrong. The bank holds no two-neuron pairs; 0.060 is SPEC4's number, read from `verdict_birth.json → rules.S1.null_s.p95` and asserted. Corrected: "the halves' ceiling (0.38) is reproduced from this bank; the two-neuron 95th percentile (0.060) is SPEC4's."
10. **REVIEW F1.** "the rule had room both ways". This holds in arithmetic only. The swapped sets left the pole off, so a reading toward H_specific needed the off-regime ranking to match the on-regime one. The guard registered for that (§8's restricted read) had 3 swaps. Corrected: "the rule had arithmetic room both ways; its null had little room to read H_specific, because the pole was off on 726 of 729 swapped sets."
11. **REVIEW F2.** "s_swap (0.013) is low for that reason as much as any". The bank does not show this. Within the range sampled, s_swap_k barely moves with the pole's activation: mean 0.015 at r < 0, 0.020 at 0 ≤ r < 0.01, and 0.019 at 0.01 ≤ r < 0.1, with a Spearman correlation of 0.07 over 729 sets. On the 16 sets with r ≥ 0.05 it is 0.041 mean (median 0.030), against a mean s_O of 0.139 on the same cases. What would happen at matched activation is answered by the pole's other clusters (item 3), not by the swaps.
12. **REVIEW F2.** "The sharper null is same-pole contexts outside both clusters on which the pole is active ... one more capture-only load." A version needs no load. It is in this bank, and for the primary cases it was in SPEC6's T_15 bank before SPEC9 launched: SPEC6's sets equal SPEC9's in 300 of 300, and `read_spec6_third.py` gives d 0.005 [0.000, 0.050] on 64 live primary cases from SPEC6 alone. A new load would confirm the result on positions outside every cluster; it would not open the question.
13. **REVIEW F4(a).** "the restricted read had no cases". This is wrong. It had 2 primary cases and 1 fresh case (3 of 720 live swaps), too few to read; its bootstrap runs over 2 neurons and 1 neuron. Corrected: "the restricted read had 3 swaps in 3 cases".
14. **REVIEW Disposition.** "the shared-driver overlap is specific to the two clusters against this null". This is supported only once "this null" is named as contexts where the pole is silent. Add the exploratory same-pole result (item 3).
15. **JOURNAL 03:05.** "Recount under seed 1 agrees on every number." The point values agree; four interval ends differ by 0.007 to 0.010:
    - s_O primary lower end 0.120 against 0.110;
    - s_O fresh lower end 0.110 against 0.120;
    - d primary [0.100, 0.157] against [0.093, 0.153];
    - d fresh upper end 0.160 against 0.167.

    REVIEW §1's own table shows these differences. Corrected: "agrees on every point value; interval ends move by up to 0.010 with the seed".
16. **JOURNAL 03:05.** "`STATUS exit=0` at 05:21:01Z, 611 s after launch". The run record (`infra/aws_pg/operations/2026-11-03_reuse_sameweights_run.md`) gives launch at 05:10:37Z and STATUS at 05:21:01Z. These are 624 s apart (0.173 h), so 0.17 h holds. Also, "Bank pulled (381 files, 9 MB)": the worktree's bank `sameweights/1/t15/` holds 379 files, 9.0 MB. Two files are not in the tree, presumably the status and log files; this could not be checked from here.
17. **JOURNAL 03:05.** "the test reaches the objection only in its weak form; the activation-matched same-pole null is `NEXT.md` item 9". Add that the bank already holds a version and it does not separate (item 3).
18. **JOURNAL 02:00.** "it is the cheapest observation that could refute the program's main sentence". The cheapest such observation was offline at 0 GPU-h: SPEC6's T_15 bank already held D′ of the pole's other clusters for primary cases on poles with two or more cases, and gives d 0.005 [0.000, 0.050] (item 12).
19. **NEXT item 9.** "other neurons' contexts read through the pole share 0.013 of the drivers with either cluster". With O* it is 0.013 on primary and 0.007 on fresh. Also: "The sharper null: same-pole contexts outside both clusters on which the pole is active". The pole's other clusters are such sets, and they are banked. Item 9's own refuting observation is "the matched sets' overlap with D′(J) within 0.03 of s_O by interval". The exploratory read meets it on the combined set (d_third 0.000 [−0.020, 0.030]) and on the fresh set (−0.040 [−0.080, 0.020]). The item should say so, and recast the load as confirmation on positions outside every cluster.
20. **Figure `fig1_sameweights.png`.** Both panel titles read "the overlap is specific to the two clusters"; they need the qualifier "against contexts where the pole is silent". The 0.38 line on the fresh panel is the primary splits' value, since no fresh split was captured. The x label "other neurons' contexts read through the pole" leaves out "pole silent"; only the footer gives it. The figure must be regenerated after the corrections.
21. **Beyond the requested list (for the register).** `results/CLAIMS.md` S51 needs the same qualifier as item 1. S52's "an activation-matched same-pole null is next" should become: read offline on the pole's other clusters, not separated (EXPLORATORY). `GRID9.md` labels the restricted read "above 0.03" (2 cases) and "below 0.03" (1 case); a bootstrap over 1 or 2 neurons cannot be read.

Not checked here: the commit hashes (no git); the builder's tiny-model check (a_P to 3e-9; no artifact in the bank); the exit codes of the four failing-input runs. Those runs left no stdout. Their JSONs show the target gate failing and both rules "not read", which is the script's exit-1 branch.

## 3. Gate tests (task B)

| gate | value (line) | failing input | real test? | notes |
|---|---|---|---|---|
| capture identity | 0.0 (≤ 1e-5) | hook on L−1: 0.358 | yes | Both readings are computed in the same job on the same 20 contexts (job record). |
| parent known number | 0.0 (≤ 0.01) | previous checkpoint: 0.195 | yes | Job record. |
| completeness | 0.001 (≤ 0.01) | wrong layer: 0.324 | yes | Job record. |
| known_spec6 | J 1.000, O* 1.000 (≥ 0.90) | next case's SPEC6 set: median 0.000 | yes, weaker for O* than it looks | See the list below. |
| exclusion | 0 members in B_t | unexcluded top 50: 3,786 members | yes | See the list below. |
| swap validity | 0 problems | swap_1 → a same-neuron case or the case itself: 243 | yes, for the neuron check only | See the list below. |
| room | 0.320 (≥ 0.20) | halves shuffled across splits: −0.060 | yes | See the list below. |
| W2, W2f | d 0.127, 0.133 (line 0.03) | none registered | arithmetic room both ways | The swapped sets left the pole off (§4), so the rule could read "H_weights refuted" on silence alone. The §8 guard had 3 swaps. |

- **known_spec6.** All 300 sets have identical top-200 indices and bitwise-equal top-200 scores (maximum |ΔA| 0). The job derives D′ from its own forward: in `reuse_sameweights.py`, `case()` calls `read()`, which calls `side()`, and SPEC6's sets enter only the `known` record. The failing input is weaker for O* than it looks: in 35 of 150 cases the next case is on the same pole, and the O* failing-input overlap has a mean of 0.157 and a maximum of 1.00. It still fails at the median.
- **exclusion.** My B_t is the top round(0.01 × 341,248) = 3,412 entries by |ā| from `abar.npz`. It equals `high_background.json` member for member; the |ā| gap at the cut is 1.3e-5. Every D′ equals the first 50 entries outside B_t of its own top-200 bank, in 1,215 case sets and 258 ceiling sets. The failing input's 3,786 members are 3,126 in the case sets plus 660 in the ceiling sets.
- **swap validity.** Re-implemented from §2's words: default_rng(9), primary then fresh, `rng.choice(len(pool), 3, replace=False)` over the cases on another neuron in item order. It equals `swaps.json` and every npz's `swap_jobs` in 243 of 243 cases. No swap is on P's neuron, none is the case itself, and none repeats. Every swapped set's tokens equal its source's capped J tokens. There are 230 distinct sources, each used at most 9 times. In 3 cases two swaps come from one other neuron, which the spec allows. The failing input exercises the neuron check, not the draw or the token check; my check above covers those two.
- **room.** All 129 splits halve O* (`ceiling.c == o_star`, asserted). The margin is 0.12. 74% of the splits reach 0.26 on their own; the 10th percentile is 0.16. The shuffled input has a median of 0.000 with 1 fixed point, and a seed-2 permutation gives the same.

**The swap draw and shared contexts.** The draw is as the spec states. No swapped marked token equals a marked token of the case's J or O*, and no source is on the pole's neuron. However, 34 of the 729 swapped sets share a corpus document with the case's J or O* contexts, under the verdict's own document rule (`searchsorted(doc_offsets, tok, "right")`). Their mean s is 0.029, against 0.017 for the other 695. One of the three active swaps is among them: L10N3963+:c3 with the source L09N10681+:c4, s 0.22 against its s_O 0.16. J and O* share no document in any of the 243 cases, which confirms the build notes.

## 4. The null's weakness (task C)

Script `read_null.py` (output `read_null.json`), `read_scale.py`, `read_extra.py`.

**The pole's activation on the swapped sets.** r = mean a_P(swap) / mean a_P(J), over all 729 sets:

| statistic | value |
|---|---|
| median | 0.0004 |
| 10th to 90th percentile | −0.019 to 0.018 |
| minimum; maximum | −0.41; 0.18 |
| negative | 352 |
| \|r\| < 0.01 | 420 |
| r ≥ 0.01 | 154 |
| r ≥ 0.05 | 16 |
| r ≥ 0.1 | 3 (all three live) |

Per context, a_P reaches a tenth of the J mean in 118 of 7,290 contexts (1.6%). Those contexts lie in 78 of the 729 sets, and only 2 sets have half or more of their contexts there. The pole's mean a_P on J itself has a median of 2.18 and runs from 0.16 to 58.2.

**s_swap_k against the pole's activation on the set.**

| sets | n | mean s | median s | share s > 0 |
|---|---|---|---|---|
| r < 0 | 352 | 0.015 | 0.000 | 0.43 |
| 0 ≤ r < 0.01 | 223 | 0.020 | 0.000 | 0.47 |
| 0.01 ≤ r < 0.1 | 151 | 0.019 | 0.000 | 0.48 |
| r ≥ 0.1 | 3 | 0.093 | 0.040 | 1.00 |
| no context at a tenth | 651 | 0.016 | 0.000 | 0.44 |
| some context at a tenth | 78 | 0.033 | 0.020 | 0.59 |
| r ≥ 0.05 | 16 | 0.041 | 0.030 | |

- Across all 729 sets the Spearman correlation of r with s is 0.07.
- Within a case, the swap with the largest r has a higher s than the swap with the smallest r in 36% of cases and a lower one in 24% (mean +0.009).
- So s_swap rises with the pole's activation, but only slightly in the range the swaps cover.
- The three active swaps:

| case | source | r | s | s_O | shares a document |
|---|---|---|---|---|---|
| L07N2194+:c0 | L14N9004+:c1 | 0.18 | 0.02 | 0.48 | no |
| L08N10948+:c3 | L04N3542-:c2 | 0.10 | 0.04 | 0.20 | no |
| L10N3963+:c3 | L09N10681+:c4 | 0.12 | 0.22 | 0.16 | yes |

**What D′(swap) looks like.**

| property (median) | D′(J) | D′(swap) |
|---|---|---|
| top score over J's top score, per set | 1 | 0.023 |
| 50th score over the top score | 0.10 | 0.22 |
| top-5 share of the summed positive scores | 0.30 | 0.21 |
| share of members in layer L−1 | 0.24 | 0.22 |
| \|ā\| rank of members | 0.45 | 0.47 |
| share of members at \|ā\| rank 1–2% (B_t-adjacent) | 0.02 | 0.02 |

- **Not concentrated on a few neurons.** The swap sets are flatter than J's, and every member has a positive score.
- **B_t-adjacent neurons in the intersections.** The share of B_t-adjacent members per set is the same, 0.02 at the median. But the intersections are enriched in them. The members of D′(J) ∩ D′(swap) sit in the top 2% by |ā| in 12.7% of cases, against 7.6% for D′(J) ∩ D′(O*) and 1.7% of all D′(J) members. The figures for the top 5% are 21.6%, 14.1% and 5.0%.
- **The same recurring neurons.** The most frequent D′(swap) members across the 729 sets are the neurons that recur in D′(J):
  - (5,10160): in 17.6% of swap sets and 12.3% of J sets;
  - (4,4791), (6,502) and (6,8603).

  Each has an |ā| rank of 1.1% to 1.9%, just outside the cut. Part of the small s_swap is these generic neurons.
- **No pole-specific "off" driver set.** The three swaps of one case overlap each other by 0.021 on average (median 0.000). Across poles at one layer, single swap sets overlap by 0.0057, against 0.0062 for J sets.
- **A different coefficient regime.** On J and O* (primary cases, from SPEC6's banked g and u of the pole) g is positive at every context, with a median of 1.77 and |c_u/c_g| of 1.09 and 1.05. So the gate and up loadings both carry the ranking.
  - On the swaps, the members lean to the up loadings: median log(|G·d|/|U·d|) −0.22, against +0.18 for D′(J) and +0.21 for D′(O*), each loading normalised by its layer median.
  - This is what the attribution formula gives with g < 0. The swaps' g and u are not banked, so this is consistent with the data, not measured.
  - So the same-weights null does not hold the weights' role fixed: it changes the coefficients of the ranking as well as the contexts.

**Is "the overlap is specific to the two clusters" supported as written?** No. The supported form: D′(J) overlaps D′(O*) (0.140 and 0.160) far more than it overlaps D′ of other neurons' contexts on which the pole is silent (0.013). So the overlap is not what the pole's weights give when they are read on contexts that leave the pole off. The same-weights objection is answered in that form only. Against the pole's own other clusters, at matched activation, the overlap is not specific (§5).

## 5. Exploratory check (task E): D′(J) against the pole's other clusters

Scripts `read_null.py` (rows in `read_null.json → exploratory_same_pole_third_clusters`), `read_extra.py`, `read_spec6_third.py`. This is not registered and was chosen by the reader after seeing the bank.

**Construction.** For each live case A, every other case B on the same pole contributes two candidate clusters:

- B's J, if B's cluster is neither A's J nor A's O*;
- B's O*, under the same condition.

Candidates are deduplicated by cluster index. Every such set was read on the same pole in the same load, in B's npz. Then s_third = the mean over these clusters K of |D′(J_A) ∩ D′(K)|/50, and d_third = s_O − s_third.

- The pole's mean a_P on K over its mean on J_A has a median of 1.00 and runs from 0.71 to 1.32. These are activation-matched active sets, which is the object NEXT item 9 asks for.
- No marked token is shared. 12 of the 108 cases share a document between J_A and some K.

| set | cases (neurons) | s_O | s_third | d_third |
|---|---|---|---|---|
| both | 108 (46) | 0.140 [0.100, 0.160] | 0.125 [0.090, 0.180] | 0.000 [−0.020, 0.030]; seed 0 [−0.020, 0.020] |
| primary | 64 (28) | 0.140 [0.080, 0.160] | 0.120 [0.080, 0.200] | 0.005 [0.000, 0.050] |
| fresh | 44 (18) | 0.130 [0.080, 0.190] | 0.150 [0.100, 0.180] | −0.040 [−0.080, 0.020] |
| K shares A's O* (sibling) | 77 (36) | | 0.140 [0.090, 0.180] | 0.000 [−0.060, 0.040] |
| K does not share A's O* | 39 (18) | | 0.100 [0.080, 0.200] | 0.000 [−0.005, 0.040] |
| both, no shared document | 96 (42) | | | 0.000 [−0.020, 0.040] |

- On the same 108 cases, s_swap is 0.007 [0.007, 0.013].
- s_O > s_third in 44% of cases, and s_third > s_O in 45%. Mean d_third is −0.006 [−0.033, 0.021].
- D′(O*_A) against D′(K) is 0.125 [0.100, 0.160].
- From SPEC6's T_15 bank alone (primary sets only), the primary row is identical: 64 cases, d 0.005 [0.000, 0.050].
- Two samples:
  - L18N2993-:c0 (fresh): s_O 0.14; its sibling L18N2993-:c1, a second new cluster on the same O*, shares 0.48 with D′(J).
  - L21N7258-:c2 (primary): s_O 0.32; its third cluster c4 shares 0.04.
- Reference for set size: D′(J) against one ceiling half of O* (median 6 contexts on side 2) gives 0.130 [0.095, 0.160], against s_O 0.140 on the same 149 cases. Halving O* barely lowers the overlap, so set size does not explain the swaps' 0.013.

**Reading.** W2's wording, applied to this comparison exploratorily, gives:

- both sets: the interval reaches 0.03 at seed 2 and lies below it at seed 0;
- fresh: below 0.03, so "H_specific refuted" on this comparison;
- primary: contains 0.03, so not separated.

NEXT item 9's refuting observation ("within 0.03 of s_O by interval") is met on both sets combined.

**Limits of this check.**

- The third clusters are the pole's top-exemplar clusters, not arbitrary active positions. So the check cannot tell "any active set of the pole" from "any of the pole's clusters".
- Either way, the (J, O*) pair is not special.
- It covers the 108 live cases on poles with two or more cases. Their s_O (0.140) equals the full set's primary value.

**What it says.** At T_15, S1's 0.12 to 0.16 is the level at which any two of a pole's clusters share top-50 drivers. That level sits between the off-pole sets (0.013) and one cluster split in two (0.38).

## 6. Verdict

The pre-registered reading is reproduced and its gates are real tests:

- the verdict at seed 0 is reproduced exactly by independent code;
- the seed 1 and seed 2 recounts agree on every point value, with interval ends within 0.010;
- the known number is bitwise exact;
- B_t is rebuilt member for member;
- the swap draw re-implements to 243 of 243;
- every failing input fires.

So W2 and W2f stand as registered: H_weights is refuted on both sets.

The write-up cannot be closed as written:

- Its conclusion, "the overlap is specific to the two clusters" and "not a property of the pole's weights read on arbitrary contexts", holds only against contexts on which the pole is silent. On 726 of the 729 swapped sets the pole's mean activation is under a tenth of its J value.
- On those sets the attribution runs in a different coefficient regime, so the null did not hold the weights' role fixed.
- The bank already holds activation-matched same-pole sets: the pole's other clusters, available before the launch in SPEC6's bank. D′(J) overlaps them as much as it overlaps D′(O*): 0.000 [−0.020, 0.030] on 108 cases; on the fresh set −0.040 [−0.080, 0.020]. This meets NEXT item 9's own refuting observation.

It can be closed after these changes:

- the prose in Results 51 and 52, the Decision, the Limits, REVIEW F1, F2, F4 and the Disposition, the journal and NEXT item 9 carry the qualifier "against contexts on which the pole is silent";
- the same-pole read is entered as a dated exploratory result, and register S51 and S52 are retagged;
- the post's sentence that the newer task runs through the older task's inputs is restated as drivers shared among the neuron's tasks;
- the figure is regenerated.

Item 9's load then becomes a confirmation on positions outside every cluster, not an open question.

## 7. Files in this directory

- `read_recount.py`: the recount, gate tests, B_t rebuild and swap draw. Run with a seed argument; outputs `read_recount_seed0.json`, `read_recount_seed1.json`, `read_recount_seed2.json`.
- `read_ceiling_unexcluded.py`: the exclusion failing input on the ceiling sets.
- `read_null.py`: the activation characterisation, the shape of D′(swap), the loadings, the exploratory same-pole check and the halves reference. Output `read_null.json`.
- `read_extra.py`: the exploratory check by set and seed, the composition of the intersections, and the across-pole single-set overlap. Output `read_extra.json`.
- `read_scale.py`: the top-score ratio, and s on the swaps with r ≥ 0.02 and r ≥ 0.05.
- `read_spec6_third.py`: the same-pole check from SPEC6's bank alone.
