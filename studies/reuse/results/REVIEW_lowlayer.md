# REUSE SPEC12 LOWLAYER review, 2026-11-03 (Opus built in two stages, Fable 5.1 coordinated and reviews)

Read-only on the bank `lowlayer/1/`, the clusters `lowlayer/clusters/` and the items. Own recount `../scripts/review/fable_lowlayer_recount.py` (output `lowlayer/recount_fable.txt`, seed 1; no study code imported): per case and load the mean a_P over J and O* from `lowlayer/<pole>.npz`, the validity, log J/O*, the break, E1 with the within-set shuffled-births null, the gain under the sign rule on logs, E2 seed-free under SPEC8's layer scale, the per-context locking and the calendar-matched percentile. Samples: before any number the capture's `t15/samples/known.json` and `new.json` (real corpus contexts with their marked tokens; the harvest-condition activation equal to the bank to every digit; the 256-window instrument within 1 to 2 percent) and three cases' J and O* contexts from the clusterer's request files (a layer-0 pole on " Entries"/" Witnesses" against " treasurer"/" Excellence"; a layer-0 pole on "In⟦ apprec⟧iating"/"⟦ disgu⟧ising" against "In⟦struct⟧able" three times from one tutorial; a layer-2 pole on "H⟦Base⟧" against "H⟦ifi⟧"/"Hi⟦Fi⟧"), all token-level jobs as expected at these layers. The different-model read is `lowlayer/read/READ_lowlayer.md`.

**Verdict.** 72 of 72 gates pass on the real checkpoints with every one of the eleven failing inputs failing. E1 0.440 [0.329, 0.545] against the within-set null's 95th percentile 0.405: not separated. The gain 1.372 [1.094, 1.747]: holds. E2 0.073 [0.005, 0.143]: H_context-event not refuted. H_token-event not separated, H_same refuted, H_artifact not refuted (its account holds for E1, not for the gain). All eight §7 predictions landed.

## 1. Verified, recount against `lowlayer/verdict_lowlayer.json`

| quantity | verdict (seed 0) | recount (seed 1) | read (seed 2) |
|---|---|---|---|
| cases; live; neurons | 84; 84; 41 | 84 (every case live) | |
| E1 share; within one step; null p95 | 0.440 [0.329, 0.545]; 37; 0.405 | 0.440 [0.333, 0.554]; 37; 0.393 | |
| gain; entering; excluded | 1.372 [1.094, 1.747]; 70; 12 + 2 | 1.372 [1.094, 1.747]; 70; 14 | |
| E2 seed-free; J; mixed | 0.073 [0.005, 0.143]; 0.525 [0.456, 0.593]; 0.451 [0.396, 0.517] | 0.075 [0.010, 0.145]; 0.525 [0.460, 0.598]; 0.450 [0.396, 0.517] | |
| E2 with the per-context validity also requiring a positive O* mean (a variant, not the spec's) | — | 0.054 [−0.018, 0.133] | |
| per-context locking J − O* | 0.191 [0.097, 0.283] | 0.191 [0.100, 0.286] | |
| calendar-matched percentile | 0.655 [0.598, 0.712] (82 cases) | 0.672 [0.602, 0.738] (70 cases, both ends of the pair required) | |
| deeper SPEC5: E1; null p95; gain; E2 | 0.300 [0.240, 0.364]; 0.275; 1.092 [1.019, 1.204]; 0.022 [−0.004, 0.049] | — | |
| dating known number | 0 of 399 births and late_primary flags differ; 147 births change under next-checkpoint q999 | — | |
| known numbers per load (harvest; instrument), worst | 0.004 (T_7); 0.0 | — | |

Failing inputs (`lowlayer/failing_input_*/`, each exit 1): `known_prev_load`, `known_next_load`, `identity_layer_above`, `completeness_minus_one`, `routes_disagree`, `clusterer_missing_sample`, `dating_next_q999`, `scale_other_load_sha`, `validity_zeroed`, `nullpower_dates_observed_shuffled`, `cases_under_floor`.

## 2. Findings

**F1. The harvest reproduces the harvest.** The capture under the harvest's own condition returns the banked exemplar activations of the known poles to every digit at 14 of 16 loads and within 0.004 at the other two, and the new poles' T_15 values equal the grid's top-50 activations exactly; the dating code returns UNITE's births on 399 existing clusters with 0 mismatches. The new poles are the same object as the harvest's, dated by the same rule; the instrument reads them under SPEC8's condition, which reproduces SPEC8's own captures exactly. Nothing in the pipeline is approximate.

**F2. The yield matched the plan and the births came late, as on the old stratum.** 84 cases on 41 neurons against the predicted 85 on 45; 0.548 at T_12 or T_13 against the old stratum's 0.603. Layer 0 gives 3 cases of the 84, layers 1 to 3 the rest, so "the low layers" here means layers 1 to 3 in the main; a layer-0 reading needs its own harvest.

**F3. E1 is not separated because the births cluster late, and the gain holds.** With 55 percent of births at two checkpoints, shuffling the births among the cases keeps many breaks within one step of a shuffled date; the null's 95th percentile is 0.405 against the observed 0.44. The gain, which compares the case's own rise into the birth with its rises elsewhere, reads 1.37 [1.09, 1.75], above 1 by its whole interval, and above other cases' same-calendar rises at the 66th percentile, so the rise into the birth is not only the late-training rise that every low-layer ratio shows. H_token-event's two clauses therefore split, and the frozen reading is "not separated".

**F4. The low-layer and deeper strata differ in degree on every quantity, now read on crossed strata.** Both sets have separate documents; the deeper set is SPEC5's 240 cases read by this spec's code. E1 0.44 against 0.30, the gain 1.37 against 1.09, E2 0.073 against 0.022, the locking 0.19 against 0.14, the calendar percentile 0.66 against 0.59. No quantity crosses in sign and no rule compares the strata, so the difference is reported, not established.

**F5. E2 sits on its line.** The lower end is 0.005 under the verdict's construction and 0.010 under the recount's seed; a variant that requires a positive O* mean for the per-context series (the recount's first reading, stricter than the spec's wording) gives 0.054 [−0.018, 0.133]. The positive reading is the spec's rule applied as written; its robustness is one seed and one construction away from 0.

**F6. Spec and process defects, recorded for the next author.** (a) E1's within-set null has little room on a late-born set; a calendar-matched break test (the null holding the birth checkpoint fixed) is the instrument the question needs. (b) The clusterer answered through Claude Code Sonnet subagents; the harness kept no transcripts, so the runbook's transcript audits were replaced by a proof-of-read gate (the agent's reported first words of the file's last context must occur inside that context); two of 256 answers failed it (their agents had seen a Read cut at contexts #29 and #31) and were re-asked. (c) The gain's sign rule drops 12 of 84 cases. (d) The known number (ii) reads at layer 3 only (one known pole with SPEC8 cases); the two-route agreement at every layer stands in for it. (e) The deeper comparison's E1 (0.300 [0.240, 0.364] against 0.275) itself reads not separated, so the strata agree on E1's form and differ on its level. (f) The §7 E2 and locking rows were predicted from the exploratory stratum's numbers (0.099 and 0.27) scaled down by the coordinator; their landing is weak evidence. (g) Layer 0 contributes 3 cases.

## 3. Disposition

Queue row 8 closes on this run: the low-layer birth is not shown to be a locked event by the frozen rule (E1 not separated) and is not the deeper birth either (the gain and E2 above their lines, every quantity higher in degree); SPEC8's drift conclusion is not overturned at layers 0 to 3. Successor, not queued: a calendar-matched break test or a set with more early-born low-layer cases. The read column above is filled by the different-model read.
