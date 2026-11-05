# REUSE, SPEC4, SPEC5 and ALWAYSON: a common-sense read of the inputs and outputs (2026-11-02)

Read-only. Every number below was printed by a script in this directory: `s1_items.py` to `s8_misc.py`, all output in `outputs.txt`. The scripts read the banked JSON and NumPy files only. Where a finding cites UNITE, the source is `interp_research-neurons-explain/infra/pg/neurons_verdict.py` and the cluster table `interp_research-neurons-explain/bank/w5/verdict/samples/q2_clusters.jsonl`.

## Findings

**1. A "birth" is not the cluster entering the pole's top 50. It is a 99.9th-percentile crossing, and the rule forces J below O* at t_b−1.**
- Where: `SPEC5_dating.md:7`, `results/RESULTS.md:108` and `:117`, `POST_full.md:5` and `:83`, `README.md:11`, `results/REVIEW_dating.md:32`. Two figure labels say the same: `scripts/figures_dating.py:87` ("t_b: the cluster enters the top 50") and `scripts/review/explore_jo.py:79` ("from the top-50 birth").
- Looked at: UNITE's `presence()` and `birth()` (`neurons_verdict.py:336-351`), joined to all 243 cases (`s1_items.py`).
- Expected: J's contexts are among P's top 50 at t_b and not at t_b−1.
- Found: a cluster is "present" at t when the median signed activation of its uncapped exemplar set reaches the pole's 99.9th percentile over the harvest corpus at t. The exemplars are read with the full harvest window. A cluster is "born" at the first t where it is present at t and also at t+1.
  - The bank matches this rule for every case: birth equals UNITE's `birth_pct` for 243 of 243.
  - J is absent at t_b−1 and O* is present at t_b−1 for 243 of 243.
  - J is present at both t_b and t_b+1 for 243 of 243.
- Consequences:
  - "J below O* before the birth" is the dating rule, not a finding. UNITE's medians put J below O* at t_b−1 in 100% of cases. REUSE's 256-token, 12-context means put it below in 93% (primary) and 96% (fresh).
  - SPEC5's D3 compares an "activation-based birth" with a "top-50 rank event". UNITE's birth is itself an activation threshold set relative to the pole's own distribution.
  - The birth was dated on full-window activations, but REUSE reads 256-token windows. SPEC5 measured a 5.5% median difference between the two at T_8 and 48% at T_1.
- Matters: weakens SPEC5's reading and the "selection" sentence. No REUSE ratio changes.

**2. The scale-free "gain into the birth" is mostly the grid-wide rise of J/O*. On the fresh (confirmation) set it is not detectable.**
- Where: Results 34 and 36, the SPEC5 Decision (`RESULTS.md:117`), `POST_full.md:83`, `README.md:11`, `REVIEW_dating.md` F3.
- Looked at: J/O* computed from `dating/1/t*/dating/*.npz` (`s5_dating.py`). For each case I took the log two-step gain into t_b and subtracted that case's median two-step gain at its other checkpoints from T_6 to T_15. Bootstrap over neurons, 2,000 draws.
- Expected: if the birth is a rise of J relative to O*, the gain into t_b should exceed the gain elsewhere.
- Found:

| set | gain into t_b over the same case's gain elsewhere | over the same checkpoint's gain in cases not born there |
|---|---|---|
| primary | 1.21 [1.09, 1.31] | 1.11 [1.00, 1.28] |
| fresh | 1.02 [0.90, 1.21] | 1.04 [0.88, 1.22] |

  - The raw two-step medians, 1.30 into t_b against 1.14 elsewhere (primary) and 1.19 against 1.16 (fresh), show the same.
  - `figures/amend5b/fig2_jo.png` (right panel) shows J/O* rising smoothly from about 0.5 at T_8 to 0.97 at T_15.
  - This is exactly `NEXT.md` item 7's planned rule. It needs no GPU, because J/O* is already banked and does not depend on any scale.
- Matters: blocks the sentence "J gains a quarter to a sixth on O* across the two steps into the birth" as a birth signature. The write-ups currently present it as "what the bank supports without a scale".

**3. "The reuse ratios ... do not depend on which dating is used" is wrong as written.**
- Where: `POST_full.md:83`; `RESULTS.md:117` says the same.
- Expected: a dating-free quantity.
- Found: the birth ratio is read at the checkpoint the dating names, and I changes with the checkpoint.
  - Result 11: median I is 0.43 for T_9 births and 0.15 to 0.22 for T_12 to T_13 births.
  - Results 3 and 15: I rises by 0.098 from birth to T_15.
  - A different dating gives different checkpoints, and so a different median. What does hold is narrower: the comparison with the null is like for like at whatever checkpoints the dating names.
- Matters: weakens; the sentence needs correcting.

**4. The high-background set is mostly a depth effect. The members that act are a few dozen extreme outliers in the middle layers, not the 1% set's bulk in the last layers.**
- Where: `NOTE_high_background.md:5`, `POST_full.md:69`, Results 24 to 27, `SPEC4_birth.md` §0.
- Looked at: per-layer |ā| (`s3_highbg.py`), B_t members inside the unexcluded sets (`s6_null_members.py`, `s8_misc.py` (b)), and the planted layers in `inputs/birth_items.json`.
- Found:
  - **The global cut mostly picks out depth.** The median |ā| of a layer rises about 100-fold from layer 0 to layer 30 at every load (T_15: 0.00033 to 0.042). So the global top-1% cut takes 7.7% to 14.3% of layer 30 and almost nothing below layer 20.
  - **Only a few dozen members ever enter a set.** At each load, 10 to 131 distinct B_t members (of 3,412) appear in the primary bank's unexcluded own and cross sets. At T_15, 658 of the 794 member slots are in layers below 26. These members' |ā| is a median 129 to 639 times their own layer's median.
  - **The two-neuron null sits in layers 5, 15 and 26 only** (18, 20 and 18 pairs). Its T_15 sets hold:
    - layer 5: no B_t members;
    - layer 15: 12 distinct members, each 130 to 240 times its layer's median;
    - layer 26: 51 distinct members.
  - **The null and the cases see different amounts of B_t.** At T_15, 284 members are upstream of layer 26. A layer-31 case pole has all 3,412 upstream.
- What this means:
  - The note's "1% of upstream neurons, in the last layers" describes the set's bulk, and that bulk is never upstream of the null.
  - The neurons that move the null and the cases are a few dozen within-layer outliers in layers 8 to 25. These are closer to the published super-activation objects that the note says this model "may lack".
  - The null's layers (5, 15, 26) do not match the cases' layers (4 to 31). The write-ups do not state this.
- Matters: weakens the method note's description of the object and where it places it in the literature. The rule readings with the exclusion stand. A per-layer outlier rule is the natural replacement.

**5. Result 37's "B_15's members are positive on a median 0.55 of positions" is a sign-blind statistic.**
- Where: `RESULTS.md:115`; the source is `dating/amend5b/verdict_dating.json → reported.B15_stability_and_token_coverage`.
- Looked at: `dating/1/t15/background_1m.npz` (`s8_misc.py` (a)).
- Found: half the members have a negative mean. Corrected for sign:
  - members carry the sign of their own mean on 0.91 of positions; for all neurons the figure is 0.53;
  - |ā| / mean|a| is 0.75 for members and 0.10 for all neurons.
  - So B_t members are always on in sign, which the reported number hides.
- Matters: a reported item with no rule. It is cosmetic, but it currently argues the wrong way.

**6. What a case looks like: a temporal split of two clusters of similar strength. Some clusters are leftover bins or a single spam text.**
- Looked at: `s1_items.py` (cluster names, ranks, sizes), `s2_contexts.py` (4,420 decoded prompts from `birth/1/t*/samples/arms.jsonl`), `s7_neardup.py`. Case list with names: `s1_case_names.json`.
- Cluster names:
  - J's name reads as a leftover bin (misc, mixed, various, other, fragments) in 46 of 150 primary and 23 of 93 fresh cases. O*'s does in 30 and 5.
  - Example of a leftover J: `L04N10274+:c2` is "miscellaneous word fragments" (` deton`, ` batter`, `adius`, `Num`). Its O* is "dose/dosage token" and holds 38 of the pole's 50 contexts.
  - Example of a J that is one text: `L22N10231+:c0` has 12 contexts from about four passages, which are two spun copies of one dating-spam article (tokens 8611 to 8658 and 165094 to 165142; the windows overlap by more than 200 tokens).
  - Coherent clusters exist too: `L30N6507-:c2` (" nursing"), `L18N6315+:c4` ("there are many/no"), `L12N5641-:c2` (the second occurrence of a repeated word).
- Context hygiene:
  - Marked tokens: 88% words, 9% punctuation, 2% whitespace.
  - 23% of windows cross a document boundary, and 13% are cut short at a harvest-window boundary.
  - No marked token sits near position 0. The shortest window is 16 tokens, and the BOS token is prepended.
  - 10 primary and 3 fresh J clusters span at most 3 distinct 256-token windows.
  - No near-duplicate text links J and O*: the maximum 6-word-shingle Jaccard is 0.08 over the decoded prompts available.
- Old against new:
  - At T_15 the two clusters are equally strong. Their median ranks are 24 (O*) and 26 (J), and J/O* is 0.97 to 0.99.
  - O* holds rank 0 in 56 of 150 cases.
  - So "old" against "new" is an ordering in time of percentile crossings, not top contexts against bottom contexts.
- Matters: consistent with Phase 0. "Task" in `POST_full.md` overstates what a case is. Twelve contexts are fewer independent passages than they look in some cases; the bootstrap over neurons does not see this.

**7. The overlap S1 survives a same-weights null. The write-ups do not test this, and it is the outside reader's first objection.**
- The objection: two context sets of one neuron share drivers simply because they share that neuron's input weights. The two-neuron null takes the weights away as well, so it cannot answer this.
- Looked at: `s4_sameweights.py`, a proxy built from SPEC4's Part A banks (`birth/1/t*/prebirth/*.npz`, read "birth").
  - Proxy attribution on a context set: mean|a_k| · s_l · |c̄_g G·d_k + c̄_u U·d_k|.
  - The proxy reproduces D′(J) at 0.64 and D′(O*) at 0.66, and reproduces the true overlap (0.10 against 0.12).
- Test: keep P's weights and swap in other cases' contexts captured at the same load (layers below L, a different neuron; about 70 sets per case).
- Found:

| set | overlap of D′(J) with the proxy on O*'s contexts | with the proxy on other contexts (same weights) | cases where O* beats the swap | weights-only top 50 |
|---|---|---|---|---|
| primary | 0.10 | 0.02 | 82% | 0.08 |
| fresh | 0.12 | 0.02 | 78% | 0.08 |

- Matters: strengthens S1. The overlap is specific to the contexts, not a product of the weights. It is a proxy, not the instrument, so it is worth one pre-registered line in the next spec.

**8. The fresh cases are independent of the seen ones and were dated with the same instrument.**
- Found:
  - 0 shared neurons (104 primary against 59 fresh).
  - 2 shared context token ids out of 1,664; 118 fresh contexts lie within 256 tokens of a primary context.
  - Both sets' births come from the same UNITE rule (243 of 243), and both use the same 256-token readout.
  - The planted neurons share no neuron with any case.
- Cases do share neurons with each other:
  - 11 primary neurons appear with both signs.
  - 41 primary and 40 fresh cases share a (pole, O*) pair with another case.
  - 23 case pairs have one case's J sharing contexts with another case's O*.
- So bootstrapping over neurons is the right unit. Matters: no issue.

**9. Signs, units, model and checkpoints are consistent. bfloat16 limits small falls.**
- Signs: a_P = σ·silu(g)·u on all 3,888 dating captures (0 mismatches). Negative poles read positive in the pole's direction in the samples.
- Model and checkpoints: `allenai/Olmo-3-1025-7B` with revisions `stage1-step0` to `stage1-step1413814` match across `jobs/reuse_ablate.py:55`, `jobs/reuse_dating.py:46` and every `metrics.json`.
- bfloat16:
  - g and u are banked at bfloat16 resolution, so one readout resolves about 0.4% to 0.8% relative.
  - The random′ falls (0.000 to 0.002) and the R_J′ fall (−0.005) are below one bfloat16 step.
  - The identity gate's "exactly 0" is a property of a deterministic bfloat16 forward, so it cannot catch smaller perturbations.
  - The forward does not meet the repo's rule "fp32 for residual-stream arithmetic". The anchor gate's cross-card spread (maximum 0.028) is the visible cost.
- Matters: cosmetic for the rules, whose falls of interest are 0.1 or more.

**10. Places where documents give different numbers or definitions for the same thing (all cosmetic unless noted).**
- **Unrelated cases' I interval:** [0.121, 0.209] in the verdict (seed 0; `POST_full.md:25`, `POST.md:23`, `REVIEW_2026-11-01.md:36`), against [0.126, 0.210] in `RESULTS.md:10`, `:56` and `REVIEW_amend2.md` F2 (seed 1).
- **The T_15 null has three values:**
  - 0.174, count-matched (`POST_full.md:21`, `RESULTS.md:7`);
  - 0.177, per layer group (`POST_full.md:21`);
  - 0.163, full-side (`RESULTS.md:93`, `NOTE:7`, `POST_full.md:69`).
  - Each is labelled where it appears. But `studies/alwayson/SPEC_qwen_alwayson.md:9` writes "falls from 0.174 to 0.065", which mixes constructions. It also writes "0.08 to 0.017 above activity-matched neurons", where `REVIEW_birth.md` F2 and F7 give 0.039 to 0.011, measured against mean-matched random neurons. That spec is frozen, but its premise carries the numbers the review corrected.
- **Scale-run hours:** 1.29 (`README.md:7`), 1.28 (`RESULTS.md:106`, `POST_full.md:85`), 1.27 of job wall (`RESULTS.md:115`). "1.06 + 1.28 = 2.35" (`RESULTS.md:115`, `NEXT.md:35`) sums to 2.34 from the printed numbers.
- **Stale README lines:** `README.md:4` says "GPU 2.681 GPU-h in all", while `README.md:7` says 8.197. `README.md:3` still says "Closed 2026-11-01".
- **The cap overrun in `POST_full.md`:** ":75 exceeded by 0.85 hours" and ":85 exceeded by 3.2 hours" are sequential, but neither is dated.
- **Case count:** `POST_full.md:81` gives "0.50 on the 150 seen cases"; it is 74 of 149 live cases.
- **Source lists:** `POST_full.md:3` and `:95` omit SPEC5, its verdict and `REVIEW_dating.md`, and the word count is stale.
- **An ambiguous phrase:** `SPEC4_birth.md:15` says "largest mean activation magnitude". This can mean |mean a| (what the code computes) or mean |a| (the weight-space note's wording). It is the source of ALWAYSON's split between 11 and 25.
- **The birth definition:** finding 1 (not cosmetic).

**11. ALWAYSON answers the note's question. The bank also shows why the overlap exists, and the write-up does not say it.**
- Verified:
  - Blocks 15 and 19 and the 128 indices equal the released manifest's `selected_neurons`, and equal the edited columns recovered from `sources/edit_edit.npz` (64 per block).
  - `results/1/samples/windows.jsonl` is ordinary web text: SQL help, a laptop article, a review, a census fact sheet, a half-marathon blog.
  - A1 is 11 by |ā| (8 + 3) and 25 by the note's mean|a| (13 + 12). Both are under 32, so the refutation stands either way.
- What the bank adds (`s8_misc.py` (c)):
  - Under mean|a|, the within-block top-1% cut is only 4.1 and 4.3 times the block median. The range gate would fail at its 10× line, so by the note's own measure these blocks barely have a distinct high-background set.
  - |ā| / mean|a| measures how always-on a neuron is. It is 0.80 to 0.85 for the top 1%, 0.31 and 0.21 for the loop set, and 0.19 to 0.22 for the block as a whole. The loop set sits at block level: it is not always-on.
  - In every block, a median 83% (minimum 64%) of the top 1% by |ā| have indices in the first 10% of the index range. So this checkpoint's FFN neurons are in a meaningful order, not an arbitrary one. A plausible cause is an importance sort during pruning or distillation; I did not verify this.
  - That ordering explains both the editor's excess of low indices and most of the 11-neuron overlap (the read's index-matched null gives 8.7).
  - `alwayson/results/RESULTS.md` Result 5 reports the correlation but not that the order is meaningful.
- Matters: the conclusion stands. Two sentences are missing.

**12. The question, the headline, and the strongest and weakest claims.**
- **The question is a real one:** is a neuron's later selectivity built from the inputs of its earlier one? That matters for how features form during training.
- **The measured answer is modest, and its direction is expected:**
  - Two subsets of a neuron's top-activating contexts share about an eighth of their top-50 direct-attribution inputs. That is more than two unrelated neurons share and much less than one subset split in two.
  - Holding the old subset's inputs costs the new subset a fifth as much as holding its own inputs.
- **Strongest claims:**
  - I′ is above the null at birth (0.207 against 0.012) and at T_15 (0.294 against 0.065), with the exclusion. The fresh cases replicate the sign (0.257).
  - S1 on the fresh cases: 0.12 against a null 95th percentile of 0.06. It is confirmatory and survives finding 7's same-weights null.
- **Weakest claims:**
  - R4, related against unrelated: the labels failed every control.
  - SPEC5's birth signature (finding 2).
  - The method note's description of the object (finding 4).
- **The headline:** "Yes under the rule fixed in the second pre-registration; no under the first's."
  - It follows from the banked numbers: 0.226 [0.170, 0.308] against a birth null of 0.031.
  - But it answers in terms of pre-registration bookkeeping, not the measured quantity. The "yes" is partial: the old drivers cost 11% of the new cluster's response, against 53% for its own drivers.
  - The program's own later results undercut its nouns. "Task": the reader found 109 of 129 old clusters not one role. "First appears": the pole already responds at about half the old cluster's level eight grid steps earlier, and the fresh set shows no gain specific to the birth.
- **What an outside reader objects to first:** the objects are an LLM's split of a neuron's top-50 contexts plus a percentile crossing, and the reference is two different neurons. Finding 7 answers the second part.
- Matters: weakens the headline, not the numbers behind it.

## The three things to fix first

1. **Correct the birth definition and the dating sentence.** In every document and figure, say what the rule is: the 99.9th-percentile presence rule, with presence also required at the next checkpoint, read on full windows. Replace SPEC5's scale-free sentence with the comparison against the grid-wide gain (fresh 1.02 [0.90, 1.21]); this needs no GPU. Drop "J below O* before the birth" as a finding. Correct `POST_full.md:83`'s "do not depend on which dating".
2. **Rewrite the high-background object in the note, the post and Results 24 to 27.**
   - State that the global cut is mostly a depth effect.
   - Say that the members that act are tens of mid-layer outliers (129 to 639 times their layer median).
   - State that the null's layers (5, 15, 26) differ from the cases' layers (4 to 31).
   - Propose a per-layer outlier rule.
   - Fix Result 37's sign-blind positive share (0.91 with the sign corrected, against 0.53).
3. **Restate the headline of `POST_full.md` in measured terms.** Give the position: 0.21 to 0.23, where two unrelated neurons give 0.01 to 0.03 and one cluster split in two gives 0.65. Add the caveats on "task" and "birth". Put the same-weights null (0.02 against 0.10 to 0.12) beside S1, so that "above two unrelated neurons" is not the only reference.
