# UNITE journal

One entry per milestone: date, what changed, why, what is open. Never backfilled. Infrastructure incidents go in `infra/aws_pg/operations/`, not here.

## 2026-10-31, before the first launch

Offline gate green: `python -m infra.aws_pg.jobs.unite_dryrun --out <scratch>` printed `UNITE_DRYRUN_OK` for rules, arm1 and arm2. `build_items.py` printed the queue's counts. Items are `results/unite/inputs/7076e7e5407b/`.

Identity: the builder found 4 real pairs on 2 poles, under the rule's 20. The same context forwarded twice decides, as the queue's rule states.

Queue change from the user before any Arm 1 data: J3 dropped. See `PREREG.md` §0.

## 2026-10-31, J0 read

Instance i-0bda2980a56894b0f, prefix `results/unite/j0/1`, STATUS exit=0, 457 s from launch to status by `pg watch`, 0.13 GPU-h.

Samples opened first, `results/j0/1/known_number.json`. Is the input what the spec says: yes, each record shows the corpus token and its 64-token context from the harvest's document (` ambition`, ` cars`, ` important`). Is the output in the expected format: yes, a signed float for each position. Is the scored quantity what the model produced: yes, `a_ours` comes from a new forward at T_15 and the comparator is not comparing a file with itself, because the wrong-checkpoint bank gives 0.161, 0.077 and 0.173 per pole.

Known number: per-pole ratio 0.0, median over poles 0.0, line 1e-2. The median is exact because g and u are bf16 and the forward is the same; the recomputed fp32 product then matches at most positions. Failing input: previous grid checkpoint's bank, median 0.161. Fails as it must.

Completeness: median error 0.00093 of the pole's max, line 1e-2. Failing input, a column from layer l + 1: 0.291. Fails as it must.

O7 loads on AMI transformers 5.9.0. Download 124 s, load 85 s, so one load is about 0.06 GPU-h, not the 0.35 estimated. The gradient path ran on 8 contexts in 2.2 s at L5 and is finite. J0 passes. J1 and J2 launch next, J2 being independent of Arm 1.

## 2026-10-31, predictions before any J1 or J2 number

F1, registered in `PREREG.md`: last 4 plus head recovers R 0.37 at H5, 0.57 at H5′, 0.77 at H4. My own expectation, no rule attached: effects will not add exactly, because the band patch and the top layers are not independent, so at least one hop will land outside its interval. Head only recovers little at H5 and more at H5′.

F2, no point prediction. My own expectation: the top-10 and top-100 sets hold a small share of the mass and recover little, so most k read neither or diffuse. Mass check first.

Arm 1, own expectation, no rule attached, written before any Gram: room passes with Δ near 0.3 to 0.5; the MLP share on half B lies under 0.50, because J0's first rise record gave MLP 0.28 against attention 1.13 and embedding 0.57 on one context; so the gradient readout may become primary. J4's median T lies above the band, p falls in the mixed range.

## 2026-10-31, J2 read

Instance i-0be084c91087c88eb, prefix `results/unite/j2/1`, STATUS exit=0, launched 01:29:39Z, last event 02:14:34Z, about 0.76 GPU-h.

Samples opened first, `results/j2/1/samples/H5__last_4_head.jsonl` and the reverse files. Is the input what the spec says: yes, wikitext-2 text with ` @-@ ` tokens, window numbers from the scored range, and the B1 and LIBERO prompts as listed. Is the output in the expected format: yes, a top token, its probability and the gold at the last scored row, NLL per token. Is the scored quantity what the model produced: yes. One right example (` in`, p 0.716, gold ` in`) and one wrong example (` .`, p 0.356, gold ` of`) for that arm.

Gates. Parent and child reproduce SINKPATCH's B3 values to every printed digit at all three hops. k = 0 reproduces the child exactly. All text parameters reproduce the parent exactly. Failing input, 36 blocks of Molmo2-4B: R −105, −45, −78, NLL 15.9 to 33.9, so it does not give R near 1. The arms `first_36` and `last_36` hold the same parameters and agree, a built-in check.

F1, last 4 plus head. All three registered predictions are refuted, each interval excludes its prediction: H5 R 0.537 [0.520, 0.556] against 0.37; H5′ 0.698 [0.686, 0.710] against 0.57; H4 0.538 [0.513, 0.565] against 0.77. The effects did not add. At H5 and H5′ this arm recovers more than the bank predicted, at H4 less.

Coupling, as observed and not registered. At H4 and H5′ the blocks and the head cannot be restored separately: H4 last 4 R −8.45, head alone R −7.97, together R 0.538. H5′ last 4 R −1.03, head alone R 0.288, together R 0.698. At H5 the head barely changed (mass share 0.000), and last 4 alone gives R 0.537.

F3 trigger. No H5 arm clears the frozen bar: the bar is on the absolute NLL's upper bound. Rule note, exploratory, dated 2026-10-31: that interval carries the between-window spread (last 4: 2.745 to 2.951), so an arm with R well above 0.5 still misses it, and the queue's parenthesis equates the bar with R ≥ 0.5. Read on R's paired lower bound, last 4 (R lower bound 0.520, mass share 0.132) and last 6 (0.549, 0.204) would clear it. The frozen rule decides: not triggered, F3 stays parked.

J5 follows J4 in the stated order.

## 2026-10-31, J1 read, direct readout

Instance i-0323b0fd8ade08e4c, prefix `results/unite/j1/1`, STATUS exit=0, launched 01:29:34Z, STATUS 02:28:48Z, 0.99 GPU-h. The scan ran at 11,245 tok/s, 1,829 s, not the 1.7 GPU-h estimated.

Samples opened first, `results/j1/1/t13/samples/pairs.jsonl` and `t15/planted_contexts.json`, before reading the gates. Is the input what the spec says: yes, corpus text with the marked token and the harvest's context, for example job L09N10171-:c3 marks `ked` in "bored and stroked", its older job marks `ends` in "the trunk ascends". Planted pair PL05_00: contexts where term A is 1.73 and term B 0.1, and contexts where A is 0.05 and B 1.21, so the sum's top contexts do split by term. Is the output in the expected format: yes, a, g, u, the rise by source, the top input neurons with A and a. Is the scored quantity what the model produced: yes. The samples show a sample defect: T_15 wrote no pair record, because no gate job is born at T_15 and the job then wrote pairs only for jobs born at that checkpoint. J4's T_15 step now writes them for all jobs.

Each load: known number 0.0, 0.0013, 0.0008, 0.0008 against wrong-bank 0.195, 0.129, 0.147, 0.079. Completeness 0.0011, 0.0010, 0.0013, 0.0011 against wrong-layer 0.33, 0.29, 0.26, 0.32. All pass and all failing inputs fail.

Window gate: median 0.029, P90 0.178, so 256 tokens. Truncation to 16: 0.296, 0.932, fails. Identity: same context twice T 1.0 on 30 contexts, the rule's branch because 4 real pairs exist; those 4 give 0.992. Two poles: −0.002, fails. W noise: W_noise 0.00312, 13.3% of half-B jobs cancelled against the 40% line; sets from no job 98.5% cancelled. Room, direct: Δ_B 0.749 against line 0.205, median ceiling 0.899, labels shuffled −0.537, passes and its failing input fails. Planted kept 18, 20, 18 pairs, no reserve used.

**MLP share, half B: 0.408, under the 0.50 line.** The frozen branch fires: the gradient readout becomes primary and must itself pass room. Restricted share 0.085, under 0.50, so the gate's failing input works. As the prediction in this journal said, MLP terms carry less than half of the rise.

Rule note, exploratory, dated 2026-10-31. The energy-matched band has n = 0 in all three terciles. Its frozen reference, `PREREG.md` §3, is sqrt(X) of real jobs, and X is a cross-product, so it is small when T is small and is not a job's energy. That defect is mine. This band reports and does not decide, so no verdict moves. An exploratory band on a real job's own ‖mean A‖ goes beside it in freeze 2.

Next: J1g, the gradient readout at T_15 on gate poles and kept planted pairs, on its registered branch. J4 waits for its room result.

## 2026-10-31, J1g read and freeze 2

Instance i-0e9b993408cb40dd7, prefix `results/unite/j1g/1`, STATUS exit=0, launched 02:34:35Z, STATUS 03:05:00Z, 0.51 GPU-h. 96 units in 1,418 s, 8,520 tok/s through forward and backward at batch 8.

Samples opened: `results/j1/samples_t15.jsonl`, written offline from the direct banks because T_15 wrote no pair record in J1. A ceiling at T 1.07 (L19N523-) has upstream neuron L17N1751 in the top inputs of both sides. A planted pair at L26 scored T 0.41 still has its two terms apart at those contexts. The gradient banks hold Grams only, with no per-context table, so the direct table is the sample record for both readouts.

Gradient readout: W_noise 0.00536, 10.0% of half-B jobs cancelled, sets from no job 99.0%, passes and its failing input fails. **Room passes:** Δ_B 0.394 against line 0.225 (m 0.2248), median ceiling 0.862, labels shuffled −0.372. Known number and completeness pass at this load too (0.0, 0.0011). By the frozen branch of the MLP-share gate, **the gradient readout is primary** for J4, and the direct readout runs beside it as a secondary.

The bands are wider through the gradient: [−0.067, 0.348], [0.036, 0.561], [0.064, 0.535] against the direct readout's [−0.026, 0.175], [−0.087, 0.166], [−0.029, 0.177]. Planted median T is 0.13 through the gradient against 0.004 direct. So two unrelated neurons share indirect paths, as the gradient counts every path. Consequence, stated before J4: on the primary readout, T near 0.3 to 0.5 lies inside the band and cannot be told from packing.

Limitation, stated before J4. The energy-matched control does not exist at usable size. On a real job's own ‖mean A‖ the pairs within 25% number 1, 2, 0 by tercile through the gradient and 0, 1 and 0 or few direct, because planted pairs carry about a quarter of a real job's ‖mean A‖ in the two deeper terciles (0.22 against 0.82, 1.8 against 9.9). T is normalised by W, so this acts through noise and not scale, but the repo's rule asks for a control matched on energy and this study does not have one. It is reported beside every band.

**Freeze 2:** `PREREG_FREEZE2.json`, committed before J4. Window 256, primary gradient, m 0.2248, W_noise 0.00536, band edges above. J4's secondary direct reading uses the direct values in the same file.

J4 plan: three pipelines, both Grams at each load, the foreign gradient Gram at births only. From J1's and J1g's rates: J4a about 2.0 h, J4b about 3.3 h, J4c about 2.8 h, 8.1 GPU-h in total. Budgets 240, 400, 336 minutes, twice each and under 420. Use so far 2.39 GPU-h.

## 2026-10-31, predictions before J4 is unblinded, own expectation, no rule attached

Gate jobs at T_15 through the gradient had median T 0.355, so on S: median T at birth between 0.25 and 0.45, inside the band, so H_grown is refuted by the frozen rule. f near 0.65, f_c near 0.05, p near 0.6, its lower bound over 0.20, so no shared input holds by the frozen rule. Median T_own − T_foreign above 0, interval excluding 0, so H_context does not hold. Median T at T_15 also inside the band, so H_own-route holds by the frozen rule. Direct secondary: median T near 0.25, above its narrower band. A disagreement between the two readouts is likely, and the primary decides. The wide gradient band makes these outcomes easier to reach, and any write-up must say so.

## 2026-10-31, rule amendment before any J4 output was read

From the coordinator, while J4 was running. H_grown and H_own-route now compare medians with medians: `PREREG.md` §13. Nothing from J4 has been read: no Gram and no `metrics.json`, only `pg ps`. Only control data informs the change. The J1g entry above had recorded the consequence that the rule then had.

The planted tercile medians, from control data: gradient 0.063, 0.217, 0.216; direct 0.0007, 0.0084, 0.0058. The J4 predictions above were written against the old rule. Under the new rule my expectation, written now, is that H_grown is not refuted on the gradient readout: real median T near 0.25 to 0.45 against a planted median near 0.15 to 0.2, with intervals that do not overlap. No rule attaches to this expectation. The earlier prediction that H_grown would be refuted stands in the record as written.

## 2026-10-31, J5 read

Instance i-03c9f4b5eda779a94, prefix `results/unite/j5/1`, STATUS exit=0, launched 03:18:43Z, STATUS 03:56:45Z, 0.63 GPU-h. The first launch attempt failed with `VcpuLimitExceeded` just after J1g ended, most likely J1g's held vCPUs, though I did not confirm that. The retry eight minutes later succeeded and the prefix was never used before it.

Samples opened first, `results/j5/1/samples/H5__top100_both.jsonl` and `tail100_both`: the same wikitext windows as J2, one right example (` in`, p 0.782, gold ` in`), one wrong (` .`, p 0.320, gold ` of`). Input, format and scored quantity are as the spec says.

Mass table before any forward: a least-changed set exists for every k at every hop. The top-10,000 neurons of 350,208 hold 5.1%, 4.4%, 4.8% of MLP ‖ΔW‖² at H5, H5′, H4; so the change is spread over many neurons and no few neurons hold it. Realized mass per arm matches the table.

Frozen reading. H5: all-MLP ceiling R 0.773 has room. "Both" sides, top against tail: k 10 R −0.006 against 0.001; k 100 0.002 against 0.002; k 1,000 0.013 against 0.021; k 10,000 0.059 against 0.136. So diffuse erosion by the rule at k 10, 1,000 and 10,000, neither at k 100. At k 10 both values are close to zero, so the rule fires on almost no recovery; only k 1,000 and 10,000 have recoveries clearly above zero with an interval on top − tail below zero. H5′ and H4: all-MLP ceiling R −0.409 and −5.725, under 0.25, so no room and no k is read. The head coupling seen in J2 is why the MLP-only ceiling fails there.

Singular-value control at H5: R −0.055, −0.093, −0.069 at k 100, 1,000, 10,000, and at k 10 the largest single component already exceeds the mass (not matched). Restoring the largest singular directions of the change makes wikitext NLL worse at matched mass, where the same mass in least-changed neurons helps. Not predicted.

F3 trigger: no arm. Top k did not recover most at any k at any hop. My expectation in this journal, neither or diffuse with small recoveries, held at H5 and could not be read elsewhere.

## 2026-10-31, J4 read

J4a i-0a459041a080c1c63, J4b i-0224429b5042b989d, J4c i-0cdd6ac1807542a17, prefixes `results/unite/j4{a,b,c}/1`, all STATUS exit=0, 2.15, 3.26, 2.49 GPU-h. Total use across all jobs 10.90 GPU-h.

Gates first. Known number and completeness pass at all 12 loads, and both failing inputs fail at all 12. 1,161 units banked with both Grams, one per pole and checkpoint as listed in the items.

Samples opened before the verdict ran, `j4a/1/t08/samples/pairs.jsonl` and `j4c/1/t15/samples/pairs.jsonl`. Is the input what the spec says: yes, corpus text with the marked token, token-disjoint sides (` animated` against ` analyze`, `mp` against `.dot`). Is the output in the expected format: yes, a, g, u, the rise by source, top input neurons with A and a. Is the scored quantity what the model produced: yes, X and W of that pair from that step's Gram. The most-shared T_8 pair's top inputs differ by neuron on the two sides at the first rows, and T 0.897 comes from the Gram's mass, not from one neuron: a reminder that T is not a count of shared top neurons.

The analysis ran at commit 48251bad. The first attempt stopped on a zsh word-splitting error before any Gram was read (`KeyError: 'T_15'`), and the second attempt is the one analysis.

Verdicts, in `results/RESULTS.md`. Primary gradient: H_grown not refuted, no shared input holds, H_context does not hold, H_own-route does not hold. The original band rule, superseded before unblinding, would have returned H_grown refuted and H_own-route holds. So §13 moved both.

Found on reading, recorded as deviation 8. The gradient foreign Gram differentiates the foreign neuron's own activation; `PREREG.md` §2 defines the foreign Gram as P's coefficients under foreign rows. The direct readout does what §2 says. So the two H_context readings are not the same object, and they disagree: 0.115 [0.096, 0.142] on the gradient against 0.008 [−0.002, 0.016] direct, where T_foreign 0.332 nearly equals T 0.339. The frozen rule on the primary still returns does not hold, and I report that it is weak. A rerun could differentiate c_g g′ + c_u u′ with P's coefficients held fixed, which would make the objects equal. That is not in the queue, and I did not run it.

Second-path check: raw NumPy T on the banked Grams matches the verdict for all 1,049 jobs within 1.2e-7 on both readouts.
