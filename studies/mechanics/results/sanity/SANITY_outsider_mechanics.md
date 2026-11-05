A hole in three papers is not a (proof of read: the first eight words of the last sentence of SPEC §10)

# MECHANICS screen run 1: the hostile outside reader (2026-11-04)

Read-only except this file. Branch `research/mechanics-sanity` at `c49dbf48b` (`research/mechanics` merged by fast-forward). Reading order: `results/RESULTS.md`, `results/screen/1/figure_mechanics.png`, `LIT.md`, then `SPEC_mechanics.md` §2 and the records after §10. The objections were written from those files alone. Only then were `READ_mechanics.md`, `DISCOVERY_mechanics.md` and `SANITY_science_mechanics.md` opened, to see which objections they answer.

Numbers marked "my check" were printed by short `python3 -I` scripts. They read `signatures.npz`, `heads.npz`, `contexts/flags.npz`, `families.json` and `metrics.json` from `/Users/abaybektursun/projects/interp_research-mechanics/studies/mechanics/results/screen/1/`. Each check states its computation so it can be rerun. They are exploratory and decide nothing. No model, no download, no API.

Units: s is a neuron's natural-text 99.9th percentile of |a| (the larger pole). R and R_nat are mean |a| / s on random tokens and on natural text. E is the position-controlled change of the signed mean from pass 1 to pass 2, in units of s.

## Summary

| # | headline | first objection | answered in the record? | cheapest settling observation |
|---|---|---|---|---|
| 1 | 1,336 neurons respond to the second pass | predictability, not repetition; a sign-symmetric shift | scale: partly (my check settles it); predictability: no; sign: partly | shuffled, reversed and predictable non-repeating second passes, loss logged; 0.1 GPU-h |
| 2 | they read induction heads | any large heads would do | partly | 8 heads matched on layer and output norm, beside the 15-head ablation; 0.1 to 0.2 GPU-h |
| 3 | repeats 8 times as often | activity, code, circularity, predictability | yes, except predictability | loss at every banked marked token, ratio within loss strata; 0.1 GPU-h |
| 4 | a family detects non-language | an offset on off-distribution input; any high-R neuron | partly | graded shuffle of natural windows; blind reader with an R-matched control; 0.2 GPU-h, about $3 |
| 5 | nearly silent on rare tokens | trivial | partly; the headline contradicts its own numbers | the forward of item 4, read by layer and position |
| 6 | layer-0 token-class detectors | known; embedding geometry | no | rank ids by the embedding's projection on the neuron's weights; CPU minutes |
| 7 | 12 of 13 repeat explanations not understood | the explainer's habit, or the test's limit | partly | the 13 poles' E and repeat rate; CPU minutes |
| G1 | one model, one checkpoint | | partly | the same screen on Q4B or G4; 0.2 GPU-h |
| G2 | families named after the data | | partly | NEXT items 3 and 2 under frozen definitions |

## 1. "1,336 neurons respond to the second pass of a repeated random-token sequence"

**Objection.** The second pass is the only part of these inputs the model can predict. A neuron that tracks low surprise, confidence or familiarity would move there too. Would a shuffled or reversed second pass, or a predictable sequence with no repeat, give the same count? And is 0.2 of s a real response for a neuron whose natural mean |a| is about 5 percent of s?

**What the record says.**
- Position is controlled (E subtracts set A's half difference), and the null is tight (E' sd 0.00125, READ item 6). For the 300 banked members, the response starts at positions 128 to 130 exactly (sanity finding 2), so it is not slow drift. That onset fits repetition and predictability equally: position 128 is where the model can first predict the next token.
- The only shuffled-pass observation is the detector gate, on one row. RESULTS 1 writes "its top neuron's excess 1.90 (pass 2 shuffled −0.0007)". In `metrics.json → gates.detector.failing_input`, the −0.0007 is the top head's score. The top neuron's own excess on the shuffled row is `E_top` = 0.314. That is 17 percent of 1.90, and above the 0.2 floor. The gate failed through the head score while the neuron stayed above the line. So the one shuffled value in the record shows the top neuron (L12N10523, an offset neuron) responding to a second pass that has no order to copy. It is one row, and the noise of a one-row E is not banked.
- There is no other neuron under shuffle, no reversed pass and no predictable non-repeating input. No loss or logit was recorded (`metrics.json` has no such field).
- The negative side is reported as a separate family (RESULTS 10, READ item 7, discovery pattern 10), not in the headline.
- On scale, M-c says the floor sets the count, and M-g gives natural activity.

**My check (sign).** Neurons above +f and below −f:

| f | above +f | below −f |
|---|---|---|
| 0.05 | 15,787 | 15,779 |
| 0.1 | 5,106 | 4,949 |
| 0.2 | 1,336 | 1,237 |
| 0.3 | 570 | 514 |
| 0.5 | 164 | 153 |
| 1.0 | 15 | 17 |

Both sides sit 99.4 to 99.5 percent at layer 7 or later. From `bins_rep` (signed bin means, already in units of s), the positive side goes from a median −0.051 on pass 1 to +0.212 on pass 2. The negative side goes from +0.056 to −0.209. On each side about two thirds grow in the magnitude of their signed mean (886 of 1,336; 813 of 1,237). So most of RESULTS 10's "neurons that fall on the second pass" fire harder in the negative direction. The study treats each sign as a pole. By that convention, the second pass moves about 2,570 neurons by at least 0.2 s, half each way, and the distribution has no break at any floor. A symmetric two-sided shift is what any change in the residual stream gives when it is read through input weights of both signs. The sign split alone does not mark a family.

**My check (scale).** For the 1,336, E is a median 3.7 times the neuron's own natural mean |a| (median R_nat 0.077), held over 128 positions. So 0.2 s is large against the neuron's typical activity and small against its strongest natural tokens (s is its 99.9th percentile). The count is a cut on a continuum: 5,106 at 0.1, 570 at 0.3.

**Status.** Scale: partly in the record (M-c, M-g); my check settles it in units the record does not state. Repetition against predictability: not answered, and the one shuffled value reads against the way RESULTS 1 presents it. Sign: partly (counted, but outside the headline).

**Settling observation.** One forward of 512 sequences for each of three inputs, with per-position loss logged:
- pass 2 shuffled within itself;
- pass 2 reversed;
- a predictable input with no repeat (a memorized boilerplate passage seen once, or the lowest-loss natural windows).

Count how many of the 1,336 and of the 1,237 keep |E| ≥ 0.2 on each. Repetition predicts that most fall to the null under shuffle and reverse, and stay there on low-loss text. Predictability predicts that they follow the loss. About 0.1 GPU-h. Stating the headline with both signs costs nothing.

## 2. "They read induction heads"

**Objection.** Removing 8 heads leaves 0.771 of the excess. Is that more than "removing attention heads changes downstream neurons"?

**What the record says.**
- Removing 8 random heads leaves 0.980, and removing the 8 negative-copy prefix heads leaves 0.990 (RESULTS 3).
- The interval [0.706, 0.839] contains the 0.75 line (M-b).
- By layer band, the two layer-7 heads alone remove 28 percent for neurons at layer 11 or below (READ item 10).
- Three of the eight heads have copying scores inside noise (S-c).
- R2 reads the token route only (amendment 9).
- LIT.md: Doan 2025 ablate the top 3 percent of induction heads and lower repetition neurons by 14 percent, against 3.5 percent for random heads. That is the same direction and order of size, on a different quantity (activation at a prompt's last token). R2 confirms a published kind of effect.

**My check (where the control heads sit).** Seven of the 8 negative-copy heads are at layers 16 to 27. The eighth is at layer 9 (prefix 0.274, copying score 0.0000 to four decimals). The top 100 neurons have a median layer of 12. On average, 1.5 negative-copy heads sit at or below a top-100 neuron's layer, against 3.5 induction heads and 4.2 random heads. Most of the negative-copy control cannot reach the neurons it is read on, so its 0.990 says little. The specificity claim rests on the random heads. Their prefix scores are −0.001 to 0.0005, and their output size was not recorded.

**Status.** Partly. "Specific to induction heads" is shown only against heads that do not attend to the copy target, with unknown output size. The structured control sits mostly downstream of the neurons.

**Settling observation.** One ablation forward with 8 non-induction heads matched to the induction heads on layer and on mean output norm over pass 2. Run it beside NEXT item 5 (all 15 heads with prefix above 0.3 and positive copying), and log the pass-2 loss under each ablation.
- If the matched heads also remove about a fifth of the excess, the claim reduces to "large heads matter".
- If they leave about 0.98 and the 15-head ablation takes the ratio under 0.5, "they read induction heads" holds.
- If the 8-head ablation barely raises pass-2 loss, the 0.77 measures redundancy between heads, not the neurons' independence from them.

Cost: 0.1 to 0.2 GPU-h.

## 3. "Their passages carry repeats 8 times as often"

**Objection.** The comparison family is matched on layer only; could activity level produce the ratio? Is the repeat flag circular with the selection? Is the ratio carried by code and lists? And a repeat continuation is the most predictable token in text: would a neuron that tracks confidence show the same ratio?

**What the record says.**
- Without code contexts the ratio is 6.2 [5.2, 9.6]; on full 256-token windows only, 6.3; in plain prose the rates are 0.230 against 0.049 (READ item 13).
- The flag undercounts: it misses the first token of a repeat, a changed slot, and a re-mention under other tokens (S-d). So the ratio is conservative.
- The ratio of medians rests on a random median of 1 context in 50. The ratio of means is 4.7 (READ item 11). The opposite pole gives 2.5 [1.25, 7].

**My check (activity).** The top 100 and the random family have the same median R_nat (0.066). Within the random family, the + pole repeat rate is unrelated to R_nat, R or s (Spearman −0.02, 0.02, 0.06). I matched the 3 nearest random neurons on R_nat to each top-100 neuron, with replacement. Those have a median repeat rate of 0.02 and a mean of 0.071, against 0.254 for the top 100. Activity does not produce the ratio.

**Circularity.** There is none. Selection used synthetic rare-token sequences, and the flag reads corpus passages. This is the study's one cross-distribution prediction. It was frozen before the data and it landed (prediction 4 [2, 10], observed 8).

**Predictability.** Not tested: the bank holds no loss at the marked tokens. One bottom-5 member's passages include a boilerplate completion ("to differ⟦ materially⟧", sanity finding 5), which is predictable with no in-context repeat. Also, 84 percent of the top 100's passages carry no flag, so the median member's strongest passages are mostly something else.

**Status.** Answered for activity, code, lists, window length and circularity. Not answered for predictability.

**Settling observation.** One forward over the banked 256-token windows of the top 100 and the 300 random neurons (about 20,000 windows), logging the loss at each marked token. Compute the repeat ratio within loss strata. If it stays above 2 when loss is matched, the neurons read repeats. If it falls to about 1, they read predictability. About 0.1 GPU-h.

## 4. "A family detects text that is not language"

**Objection.** Rare-token input is far off the training distribution, and a neuron pushed to a fixed offset there is not obviously detecting anything. Junk web text is the closest thing in the corpus to that input. So any neuron with a large rare-token response may have junk among its strongest passages.

**What the record says.**
- Blind support: the R5 reader's sentences mention junk for 16 of 54 high-R sets, against 1 of 60 random sets (S-e).
- The passages are not rare-token text: 0.42 of the preceding tokens lie outside the top 1,000 ids, against 0.38 for random neurons.
- The analyst's labels, made knowing R: 19 of 24 against 4 of 72.
- Rarity and incoherence are not separated on the random-token side (S-b).
- NEXT items 2 and 8 hold the tests.

**My check (range).** I took the 134 banked induction and position members with R ≥ 0.5. Their signed mean on random tokens has a median magnitude of 0.68 s, about 10 times the neuron's natural mean |a|. The corpus top 50 on the pole of the same sign have a median |a| of 3.0 s (top 1: 4.8 s). The two quantities differ: one is a mean over all random positions, the other is the 50 strongest of 20.6 million tokens. So this says only that random tokens do not push these neurons past what text does. It does not support "saturation".

**My reading of the blind support.** The quoted contrast is mostly family against random.
- Within the induction family, the same sentences mention junk for 5 of 15 sets with R ≥ 0.5 and 8 of 42 sets with R < 0.3 (sanity finding 6). That is 0.33 against 0.19, a difference of 0.14, under the 0.15 line of pattern 2's refuting observation.
- The reader saw the + pole of induction sets. For 50 of the 51 members with R ≥ 0.5, that is the pole opposite the offset. The discovery labels also found junk on 4 of 6 opposite-sign poles. Junk at both poles is what a neuron with large variance on unusual text would show; a detector would carry a sign.
- Nothing shows that the model uses the offset. These neurons were not ablated on junk text against clean text.

**Status.** Partly. Answered: the passages are not rare tokens, and the offset lies inside the natural range. Not answered: whether any high-R neuron shows junk passages, whether the offset tracks incoherence or rarity, and whether "detects" is earned.

**Settling observation.**
- NEXT item 8 with a dose: natural windows with 0, 25, 50 and 100 percent of their tokens shuffled (frequency matched by construction). A detector predicts that the offset grows with the shuffled share. A rarity response predicts little movement.
- NEXT item 2's blind reader with two controls: layer-matched low-R neurons, and high-R neurons that change sign (the 25 percent of the 339 neurons with R ≥ 0.5 that do not keep one sign).

Cost: about 0.2 GPU-h and about $3.

## 5. "The network is nearly silent on rare-token sequences"

**Objection.** Trivial, and possibly false. The 0.3 line is six times a typical neuron's natural activity, so few neurons clearing it says little about silence.

**What the record says.** READ item 17: the median neuron gives 0.72 of its natural mean |a| on random ids. By layer, layers 0 and 1 are 2.96 times as active as on text, layers 8 and 9 about 1.0 times, and layers 26 to 31 0.33 to 0.46 times. S-a shows that the deep quieting sets in after position 4. S-b: these are rare tokens.

**Status.** Partly. The numbers are in the record, but the headline does not follow them. A median of 0.72 is not "nearly silent". The informative content is the profile by depth and position: early layers more active, deep layers quieter after the first few positions.

**What would make it informative.** The same profile (R / R_nat by layer and position) on three inputs: rare-token random (banked), frequency-matched shuffled natural windows (the forward of item 4), and natural windows by position (not banked). If deep quieting appears on the shuffle, it tracks incoherence. If it appears only on rare tokens, it tracks rarity. No GPU time beyond item 4's forward.

## 6. "Layer-0 token-class detectors"

**Objection.** A layer-0 neuron reads little more than the current token's normalized embedding. It responds to a region of embedding space, and tokens of one kind lie close together in that space. That two disjoint id samples agree on the class is what embedding geometry predicts.

**What the record says.** The discovery file itself states that Gurnee 2023 and 2024 find token neurons in early layers from corpus labels (LIT.md sections B and C). Its claim of novelty is that random ids recover the class (K12, exploratory). The record has no baseline built from the embedding.

**My check.** At layer 0 the median T is 0.66, and T ≥ 0.9 holds for 268 of 11,008 neurons (2.4 percent). On random ids the current id explains most of every neuron's variance at every depth (READ item 15). So a high T on these inputs is partly a property of the input, which has no context to integrate.

**Status.** Not answered.

**Settling observation.** Weight-only: rank all ids by the neuron's response to the normed embedding alone (the gate and up projections, with layer-0 attention dropped). If the top 100 of that ranking contain the corpus top ids' class and the narrow set's top ids, the class is embedding geometry, and the finding recovers known structure. CPU minutes on a `pg` instance; the weights do not come to the laptop. A new result is more likely in the unopened group with T ≥ 0.9 in layers 15 to 21 (856 neurons).

## 7. The explainer-failure sign (13 explanations, 12 not understood)

**Objection.** The explainer may write "it repeats something earlier" when it cannot find a role. Then the sentence is a symptom of not understanding, not evidence that the neuron reads repeats.

**What the record says.**
- Amendment 10 and LIT.md's already-done item 1: 23 regex hits were read one by one. 13 describe an in-context repeat, and 12 of those are UNK-F, against a base rate of 235 of 600 (about 5 expected).
- The audit stories (`studies/already-clean/writeup/stories/C_three_models.md` §4) count 44 such explanations over three models, 36 not understood. Their writer texts fire weakly (median blind max 0.128 against 0.626). The story reads this as "a test built on short standalone texts cannot carry in-context jobs".
- R4: the 300 audited neurons hold 0 induction neurons, against 1.16 expected (READ item 14). So none of the 13 is among the 1,336.
- The 13 poles are not listed in the record, and their source file is no longer on disk.

**My reading.** Three readings fit:
- the explainer's habit;
- the test's short texts cannot contain the repeat;
- the neuron reads repeats, and one sentence cannot capture it.

The record's evidence favors the second for the 44. That reading puts the failure in the test. It also means the explainer named the variable in plain language, which is the opposite of "not interpretable as language". The habit reading is untested. 12 of 13 is far above the base rate, but the base rate is the wrong null if repeat explanations fail by construction.

**Status.** Partly.

**Settling observation.** List the 13 poles. Read their E and R from `signatures.npz`, and fetch their top-50 contexts for the 3-gram repeat rate (the contexts step without a model, CPU minutes). The habit reading predicts repeat rates at the random family's 0.02 to 0.05. Real repeat reading predicts the low-R induction members' 0.20 or more. NEXT item 1 then measures the false-positive side: how often the explainer writes repeat language for layer-matched random neurons.

## G1. One model at one checkpoint

**What the record says.** This is listed under RESULTS "Limits known now", and NEXT item 6 queues other checkpoints of the same model. There was one draw of sequences (S-12), one repeat length (128), and rare tokens only (S-b). LIT.md section A reports neurons that change on repeats in GPT-2, Llama, Pythia and Gemma models, so R1 and R3 are unlikely to be specific to OLMo. The offset family and the deep quieting have no published counterpart in LIT.md, and they rest on one model and one input distribution.

**Status.** Partly. No second model is queued.

**Settling observation.** The same screen, code unchanged, on one of the two other models the audit covered (Q4B or G4), with a fresh seed of sequences. Freeze two predictions first: the share of neurons with R ≥ 0.5 that keep one sign, and their junk rate. About 0.2 GPU-h.

## G2. The exploratory families were named after seeing the data

**What the record says.** Every exploratory sentence is labelled (RESULTS 11 to 15, K10 to K13), and each discovery pattern has a refuting observation in NEXT. The cut points (R < 0.3, R ≥ 0.5, T ≥ 0.9) were chosen after unblinding. The interval for the two kinds, [−0.24, −0.12], is computed on the same 300 neurons that suggested the split. The only blind support is a keyword count over the existing reader sentences (S-e).

**Status.** Partly. The labels are honest, but none of the held-out tests has run.

**Settling observation.** Freeze the family definitions as written. Then run NEXT item 3 (ranks 301 to 600, contexts only, 0.1 GPU-h) and NEXT item 2 (the blind reader, with the R-matched control of item 4).

## Wording the record should change (found in this read)

1. RESULTS 1 and the SPEC's post-unblinding record: "(pass 2 shuffled −0.0007)" is the head's score. The top neuron's excess with pass 2 shuffled is 0.314 (`metrics.json → gates.detector.failing_input.E_top`).
2. RESULTS 7's title: the median neuron sits at 0.72 of its natural level on random ids (READ item 17). The numbers do not say "nearly silent".
3. RESULTS 10: 813 of the 1,237 grow in magnitude on pass 2, in the negative direction. "Fall" describes the sign only.
4. RESULTS 3: the negative-copy control sits mostly downstream of the neurons it is read on.
5. S-e and K11 quote the contrast of high-R against random. The contrast within the induction family is 5 of 15 against 8 of 42.
6. The figure: panel c's title is cut at the left edge (its letter is missing). Panel a colors only the positive side of a symmetric cloud.

## What I would say about this study in one paragraph if asked by a colleague

This is a careful screen with one solid result and a frame it has not yet earned. The solid result: neurons picked because their mean activation shifts on the second pass of a repeated rare-token sequence carry repeat continuations among their strongest corpus passages 8 times as often as layer-matched neurons (6.2 without code, 4.7 by means). That ratio does not come from code, list pages, window length or activity level. Neurons that read repeats are already reported in GPT-2, Llama, Pythia and Gemma models, so this is an OLMo-3 count, not a new kind of neuron. The count of 1,336 is also one side of a symmetric distribution: the same repeat moves as many neurons down as up, at every floor. The study cannot yet say whether these neurons track repetition or the model's confidence, because no input separates the two. The record's one shuffled-pass check is quoted as −0.0007, which is the head's score; on that shuffled row, where the order cannot be copied, the top neuron itself keeps 0.31 of its 1.90. The head ablation removes a quarter of the excess, and its specificity rests on 8 random heads that do not attend to the copy target and whose output size was not measured. The offset neurons with junk passages are the most interesting new observation and the least tested: one model, rare tokens only, defined after the data. Their blind support mostly separates a family from random neurons, not high-R from low-R neurons. The link to the audit's explainer failures, which motivated the study, was not measured: R4 had no room, and R5 asked a question the excerpt could not answer. I would cite the induction-neuron screen and R3. I would not yet cite anything about neurons whose computation is not interpretable as language.

## The single change that would most raise my confidence

Before any further interpretation, run one control forward and report E for both signs (about 0.1 GPU-h). It puts the repeated set beside a shuffled second pass, a reversed second pass and a low-loss passage with no repeat, and it logs per-position loss. This decides whether R1 and R3 measure repetition or predictability. Every later reading depends on that answer: the two kinds, the offset's relaxation on the repeat, and the repeat vocabulary that NEXT item 1 would give the explainer. If the neurons follow the loss and not the order, the headline becomes "neurons that track the model's confidence". That is a different variable, and LIT.md already lists it (Stolfo 2024's confidence-regulation neurons).
