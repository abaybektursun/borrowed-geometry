A hole in three papers is not a (proof of read: the first eight words of the last sentence of SPEC §10)

# MECHANICS screen run 1: a common-sense read of the inputs and outputs (2026-11-04)

Read-only. Branch `research/mechanics-sanity` at `79c93cd1c`. The bank's large files were read by absolute path from `/Users/abaybektursun/projects/interp_research-mechanics/studies/mechanics/results/screen/1/` (`signatures.npz`, `heads.npz`, `flagged.npz`, `contexts/`, `samples/`, `reader/`), with `python3 -I` and numpy only. Every number below was printed by a short scratch script reading those files; the task allowed one committed file, so each finding states its computation in "Looked at" so that it can be rerun. The harvest bank named in `inputs/bank_fields.md` (`../interp_research-neurons-harvest/...`) is no longer on disk, so the per-pole q999 for all neurons and `tokens.npy` were not available; where a finding needs them it says what it used instead. No model, no download, no API.

## Findings

**1. The random sequences are what the spec says, and the "random" draw is rare-token text.**
- Where: SPEC §2 inputs and amendment 5; RESULTS 7 ("The network is nearly silent on gibberish") and the Decision ("non-language-like input").
- Looked at: the 10 sequence rows and 2 natural rows of `samples/mechanics.jsonl`, decoded text and ids. To test the top-1,000 exclusion without `tokens.npy`, I rebuilt an approximate corpus count from the `window_ids` of all 174,700 banked contexts, each corpus position counted once (14,849,445 distinct positions, 72 percent of the 20.6M-token corpus), and ranked ids by it.
- Expected: random rows of 256 ids with no BOS inside them; the 4 repeated rows exact copies at 128; no common word or punctuation; rare pieces present.
- Found:
  - The rows read as token soup: ` FallenAILS.flatten(buttonistogramblock Saturday44flate([\r\n almondamax cooperative...`; code pieces, foreign words, broken bytes. `ids[128:256] == ids[0:128]` in all 4 repeated rows; the A, B and narrow rows have 0 equal positions between halves. No row contains id 100257; the job prepends it (`x_of`, model index 0) and `PosSum` drops index 0, so BOS sits where §2 says.
  - The 40 most frequent ids of the approximate count (`,`, ` the`, `.`, ` and`, ` to`, ...) never appear. Of 4,608 drawn ids (10 rows plus the 2,048 narrow ids), 0 are in the approximate top 300 and 1 in the approximate top 1,000 (id 587 `ak`, approximate rank 983, a boundary case of the estimate). Ordinary words outside the top 1,000 do appear (` import`, ` although`, ` Saturday`).
  - The drawn ids are rare: their median approximate count is 16 in the 14.8M covered positions (about 20 in the full corpus); 29 percent occur 5 times or fewer. The natural rows' median id occurs 8,749 times. The narrow ids (median 18) and the 32 copying-score ids (median 19) are the same kind.
- What this means: the inputs are correct. But uniform sampling over 90,952 ids makes every sequence a run of tokens that occur about once per million tokens of text, several hundred times rarer than a typical text token. "Gibberish" and "non-language-like input" in RESULTS are rare-token sequences specifically. The screen has no frequency-matched random control, so rarity and incoherence are not separated for anything measured on these sets (R, the deep-layer quieting, the offsets, F).
- Matters: wording of RESULTS 7 and the Decision; a limit to add. No rule changes.

**2. The pass-2 window lines up with the repeat exactly; no off-by-one.**
- Where: SPEC §2 (E, the head score); `infra/pg/mechanics.py` (`head_index`, `PosSum`, `half_diff`, `CopyScore.targets`, `window_ids`, `repeat_flag`).
- Looked at: the code's indices, and the per-position means in `flagged.npz` for the 300 induction-family neurons: median over neurons of (posmean_rep − posmean_A) / s at positions 122 to 139.
- Expected: no response before position 128; a rise from 128 (the first token whose earlier occurrence exists) and more from 129 (the first 2-gram match).
- Found: median (rep − A) / s is 0.0003 at 126, 0.0002 at 127, 0.095 at 128, 0.260 at 129, 0.331 at 130, 0.48 by 139; at positions 0 to 5 it is 0.0001 to 0.0013. Per neuron, the first position above half the pass-2 level is 128 for 48, 129 for 95, 130 for 52. Head score queries are model indices 130 to 255 (sequence 129 to 254) against keys at model indices 3 to 128 (sequence 2 to 127, the token after the earlier copy); the copying target is `row[half + i + 1]`, the token at the attended key. Sample positions 5 and 133 hold the same token (`block`). The natural windows are the harvest windows' first 256 tokens with BOS first, and R_nat skips window position 0 as the harvest does.
- What this means: E, E_early, the head score and the copying score read the positions the spec names.
- Matters: none; it confirms.

**3. The first-positions family is mostly deep neurons that go quiet on rare-token sequences after position 4; at positions 0 to 3 they sit at their natural-text level, not above it.**
- Where: RESULTS 8 ("The excess decays smoothly"), K8, the Decision ("Deep-layer neurons track distance from the start of the window"), errata M-f, discovery pattern 6.
- Looked at: for all 12,875 neurons with F ≥ 3, the mean |a| / s at positions 0 to 3 and 4 to 255 on set A, reconstructed from R and F (late = R·256 / (252 + 4F), early = F·late; checked against `flagged.npz posabs_A` to 2.4e-7), each divided by the neuron's natural-text level R_nat. The same from `posabs_A` for the 300 banked first-family neurons and the 300 random-family neurons. Ten banked profiles (ranks 0, 30, ..., 270 by F) and the contexts of five members beyond the discovery's top 20 (ranks 30, 60, 90, 120, 150).
- Expected, if "first positions" names an early excess: activity at positions 0 to 3 well above the neuron's natural level, and a late level near it.
- Found:
  - Over the 12,875: early / R_nat has median 0.97 (10th to 90th percentile 0.67 to 1.71); 93 percent are below 2 and 4 percent at or above 3. Late / R_nat has median 0.29; 91 percent are below 0.5.
  - Banked 300: early / R_nat 1.84, late / R_nat 0.29; the random family: 1.11 and 0.80.
  - Across layers, the median F tracks the median R / R_nat (correlation −0.82): layer 26 has the most F ≥ 3 neurons (1,319) and the lowest R / R_nat (0.35). F ≥ 3 neurons have R / R_nat 0.30 against 0.75 for the rest.
  - Examples: L26N5811 is about 0.03 s at positions 0 to 3 with R_nat 0.032, then 0.004; L23N5087 is 0.04 early with R_nat 0.048, then 0.007. The top neuron L23N4399 is the other kind: 0.55 s at positions 0 to 3 (0.69 at position 0) against R_nat 0.035.
  - The five opened beyond the top 20 (L23N6692−, L15N6777−, L10N328+, L26N5811−, L28N4340+) carry ordinary passages (` live` in "live up to it", ` for` after "looking", RSS date lines at a = +66) with rank-0 window positions 225, 1873, 2004, 1091 and 909; 2 of their 50 rank-0-to-9 window positions are under 16. Over the family, 18 of 300 neurons have at least 25 of 50 contexts (either pole) at window positions under 16 (random family: 1 of 300), and 4.5 percent of the family's 30,000 contexts sit there (random 1.2 percent).
- What this means: F is a ratio, and for most of the family the ratio is large because the denominator falls, not because the numerator rises. RESULTS 7 (deep layers a third to a half as active on random ids) and RESULTS 8 are one observation counted twice. "Window-start neurons" are a real kind among the top members, about 18 of the 300 banked, not the family.
- Matters: blocks the sentences "The excess decays smoothly" and "Deep-layer neurons track distance from the start of the window" as descriptions of the family; RESULTS 8 and K8 need rewording.

**4. The head scores make sense; the copying sign certifies 5 of the 8 induction heads, and for the other 3 it is a coin flip.**
- Where: amendment 2; RESULTS 3 ("the response is specific to induction heads"); `metrics.json heads`.
- Looked at: `heads.npz` score, repeated, A and copy for the top 8, the negative 8 and the random 8; the copying score of every head with prefix score under 0.01 (855 heads that do not attend to the target at all), by layer band of ±3 layers.
- Expected: a strong induction head puts most of its attention on the token after the earlier copy on an exact repeat; a random head looks the same on both inputs, near or below uniform; the copying sign separates copying from suppressing heads.
- Found:
  - (15,5): 0.9607 of its attention on the target on the repeated set, 0.0019 on set A. Uniform attention over the keys averages 0.0054; the random heads give 0.0014 to 0.0050 on both sets (difference −0.001 to +0.001), so their attention to the target is chance or below, the rest going to the BOS sink. Eleven heads exceed 0.5, twenty exceed 0.3. A prefix score of 0.96 on an exact repeat of rare tokens is what a strong induction head should show.
  - Among the 855 non-attending heads, 51.9 percent have a positive copying score; it is noise around 0, with |copy| median 6.5e-5 (layers 0 to 7) to 1.2e-3 (layers 24 to 31). Over all 1,024 heads, 575 (56 percent) are positive, close to that coin-flip rate.
  - Three of the ablated eight sit inside that noise: (7,5) copy 1.29e-4, (13,19) 2.93e-4 and (12,24) 1.12e-4 are at the 63rd, 66th and 34th percentile of |copy| among non-attending heads of their layer band. (7,26) at 9.2e-4 is above every head of its band. The four at layers 15 to 23 score 7.4e-3 to 0.178, far outside.
  - The sign check removed two heads from the top 10 by prefix: (20,15) and (26,29), both late, with clear negative scores (−0.013, −0.083).
- What this means: "top 8 by prefix score among heads with positive copying" is in practice "top 10 by prefix, minus two late suppressing heads". For three of the eight, "copies positively" is not measured; this is the direct-path limit the read raised (item 10), now with its null. "575 heads copy positively" in RESULTS 3 is a count of signs that are mostly noise, not evidence that copying is spread over many heads. R2 tests prefix-matching heads; whether they copy is open for those three.
- Matters: weakens "positive copying" as a property of the ablated set and "575 heads copy positively" in RESULTS 3; R2's reading is unchanged.

**5. The induction neurons' passages: the top ones are not repeats, the flag fires on real repeats, and it misses several kinds a person would call repeats.**
- Where: RESULTS 4 and 12; the spec's discovery record ("about two thirds read repeats"); `contexts/*.jsonl`.
- Looked at: ranks 0 to 3 of the + pole of the 5 top and 5 bottom induction-family neurons (by E; E 1.88 to 1.20 and 0.39); 6 randomly drawn flagged contexts each from the induction and random families with the length of the matching run and the lag to the earlier copy; the repeat-rate distribution of the 199 members with R < 0.3 against the random family's.
- Expected: repeated passages near the marked token; a flag that fires on repeats and stays off elsewhere.
- Found:
  - Top 5: L12N10523+ (repeat rate 0.00) marks the space in forum headers `#6 22.04.2018 at 18:59` and `://` in download-spam links; not repeats. L10N4746+ (0.14) marks shuffled near-repeats (`Fully licenced to to build interstate and Fully licenced build⟦ interstate⟧`). L14N844+ mixes tag lists and quote headers. L08N10704+ (0.66) marks a duplicated paragraph (runs of 12 and 19 tokens). L14N2139+ fires hardest (a = 6.66, 5.84) at the first token of a repeated run (`chieftain.N,⟦ strength⟧ stacking blade vortex` after `U, strength stacking blade vortex chieftain`; `Matt Davidson\n\n⟦Illustr⟧ation: Matt Davidson`), and both carry flag 0.
  - Bottom 5 (E 0.39): compound identifiers whose parts appeared earlier (`mu_line⟦_overlay⟧`), a template repeat with a changed number (`from the inventory of the 11 heads ... within the⟦ inventory⟧ of the 14 heads`, flag 0), a re-mention under another tokenization (`tempera` then `⟦ Temper⟧a`, flag 0), boilerplate completion (`to differ⟦ materially⟧`).
  - The flag fires on real repeats: the random family's six sampled flags are a repeated title, a repeated phrase, a repeated schedule line, a citation format, a repeated spam line and a re-mentioned word. In the random family 43 percent of flags are the minimal 3-token run (induction 23 percent); median runs 4 and 6.
  - Of the 199 members with R < 0.3, 52 percent reach a repeat rate of 0.20 or more, and 40 percent sit within the random family's 90th percentile (0.14). Over all 300, 35 percent exceed the random family's 95th percentile (0.22).
- What this means: the 3-gram flag is conservative: it misses the first token of a repeat, a changed slot, a change of case or tokenization, and copies more than 255 tokens back. R3's 8 [4, 12] is likely an underestimate, and its reading stands. "About two thirds read repeats" counts the R < 0.3 kind, not neurons shown to read repeats; by the flag, about half of that kind (about a third of the family) does.
- Matters: the sentence of record for R1 in the spec's discovery record and RESULTS 12 ("read repeats in text") should give the measured share.

**6. The offset neurons' offset-sign passages are junk text in 4 of 5 opened, and the junk is not rare-token text.**
- Where: RESULTS 13, K11, discovery pattern 2.
- Looked at: 5 induction members with R ≥ 0.5 beyond the discovery's top 20 (ranks 20, 27, 29, 30, 31: L11N7426, L19N9946, L29N2427, L10N9937, L09N2370), ranks 0 to 3 of the pole matching the random-token offset and ranks 0 to 1 of the other pole. For all 51 such members and the comparison families: the share of the 64 tokens before each marked token that lie outside the approximate top-1,000 ids (finding 1). The R5 reader's "why" sentences searched for spam, garbled, corrupted, spun, nonsense, OCR, misspelling and similar words (a crude keyword count).
- Expected, if the offset neurons read "incoherent text": junk passages on the offset's sign.
- Found:
  - 50 of the 51 have a negative offset, so the offset-sign pole is the − pole, the opposite of the + pole that R3 and the discovery's induction section opened.
  - − poles: L11N7426 `Where to find Java experts for consultation on file handling project troubleshooting⟦?⟧` (generated SEO questions); L19N9946 `we ’ re moving IVCs readily by⟦.⟧` (spun text); L10N9937 `Catchy Royal bluings his piercing⟦ness⟧ picnic inductively` (word salad); L09N2370 `Anselmo nobbiest Penny-farthings deg⟦auss⟧es` (word salad). The fifth, L29N2427− (a = −24.7), marks `)\n\n` in a concordance list `Stagger (20 Occurrences)`, repeat rate 0.48; a list, not junk.
  - Rare-token density of the 64 preceding tokens (median over neurons): offset-sign poles 0.42, other poles 0.41, R < 0.3 induction members 0.41, random family 0.38 and 0.39; the random-token rows are 1.00. The junk passages are made of ordinary tokens.
  - The blind reader's sentences: 16 of 54 sets from neurons with R ≥ 0.5 mention junk text (11 of 39 position, 5 of 15 induction), against 8 of 42 sets from induction neurons with R < 0.3 and 1 of 60 random sets; the reader saw the + pole for induction sets.
- What this means: an independent look supports "incoherent text" for these neurons, and rarity of the tokens does not explain their natural passages. The R5 sentences are a blind pointer already in the bank, cruder than the planned blind test.
- Matters: supports K11; no change needed beyond citing the blind pointer.

**7. The reader's labels are defensible; the question could not see a repeat role in these sets.**
- Where: RESULTS 6 and the Decision ("which a role-reading reader calls mixed in 55 of 60 cases"); `reader/keys`, `reader/explain/responses`.
- Looked at: 20 answers beside their sets (6 induction, 5 position, 5 random, 2 same-document, 2 mixed; `default_rng(20)`), plus all 13 real sets labelled coherent; per induction set, the number of its 12 contexts with the repeat flag; for every flagged induction context, the lag from the most recent earlier 3-gram to the marked token.
- Expected: labels a person would give to the question as asked, and a question that can return "coherent" for a set of repeat continuations.
- Found:
  - Labels: I would give the same label to 20 of 20. Two coherent calls are generous: random L15N8360− ("speech-attribution transition" over `.\n\n`, ` comments`, ` about`, `,`) and position L10N3728− ("mid-word fragment" for ` Text` in "Textures", which is word-initial). The same-document controls (`umm` × 9, ` intolerance` × 6) are trivially coherent, as built.
  - Induction sets hold a median of 2 flagged repeats of 12 (mean 3.4); 30 percent hold none, 28 percent hold 6 or more.
  - For the flagged induction contexts, the earlier copy is a median 70 tokens back and lies outside the 64-token excerpt in 55 percent of them (random family: 50 percent). The reader cannot see the repeat in most repeat contexts.
  - When it can, the question overrides it: for L09N6550+ (12 of 12 flagged) the reader wrote that most tokens are "the final word of a repeated phrase" and answered mixed because the words differ in part of speech. 7 of 60 induction "why" sentences mention a repeat or an earlier occurrence, against 1 of 60 random.
- What this means: R5 asked for a shared word kind over sets that are mostly not repeats by the study's own flag, with the earlier copy usually out of view. "Mixed in 55 of 60" carries no information about repeat reading.
- Matters: the Decision's clause should go or be reworded; RESULTS 6 already says the rule had no room.

**8. The figure still reads R4 as "not separated".**
- Where: `results/screen/1/figure_mechanics.png` (committed at `3366f33dc`, before the errata); `verdict_mechanics.json rules.R4.reading`.
- Looked at: the four panels against RESULTS 2 to 6.
- Expected: each panel's title equal to the reading of record.
- Found: panel a (E against layer, line 0.2, null 99.9th percentile, heads' layers 7, 12, 13, 15, 19, 23) and panel b (R3 8 [4, 12]) and panel d (R5 +0.050 [−0.033, +0.150]; induction 0.083, position 0.100, random 0.033, same-document 0.967, mixed 0) say what their titles say. Panel c's title is "R4 difference +0.000 [+0.000, +0.000]: not separated", over two points at 1.00; RESULTS 5 and errata M-a say cancelled (no room). The verdict JSON's R4 reading is still "not separated". Panel a draws the negative side (1,237 neurons below −0.2, layer profile matching the positive side: 138 to 164 per layer at 10 to 14) with no line or count.
- What this means: the figure carries the old verdict silently (CLAUDE.md, provenance 4).
- Matters: regenerate the figure with R4 labelled cancelled (no room); the frozen JSON stays, with RESULTS citing the errata.

**9. The larger-pole scale is harmless for the banked families; for a 4-fold neuron it shrinks a small-pole response up to 4-fold.**
- Where: amendment 1; RESULTS 2 ("at a fifth or more of their natural scale").
- Looked at: the two pole q999 values that `reader/keys` banks for the 180 real-set neurons (s equals their maximum for 180 of 180); for the 60 induction-set neurons, E rescaled by the q999 of the pole where the pass-2 mean sits; the median top-50 |a| per pole from `contexts/flags.npz` as a proxy for the 51 offset neurons (it agrees in sign with the q999 ratio for 84 percent of the 180).
- Expected: poles within a factor of 2 for most neurons; for a 4-fold neuron, a response on the small pole read at a quarter of its own scale.
- Found: larger / smaller pole has median 1.41, 90th percentile 2.11 and maximum 3.35 over the 180; none is 4 or more (`inputs/bank_fields.md` gives 4.47 at the population's 99th percentile, so about 2 percent of neurons). Rescaling to the pass-2 pole changes E by a median factor of 1.00 for the 60 induction neurons (3 of 60 by 1.5 or more, maximum 2.11).
- What this means: for a neuron whose poles differ 4-fold, E, P and R are in units of the big pole, so E = 0.2 asks for 0.8 of the small pole's own q999. The induction count is a lower bound with respect to this choice; the bias against small-pole responders cannot be counted without the per-pole q999 of all neurons, which is not on disk.
- Matters: none for the readings. "Natural scale" in RESULTS 2 means "the larger pole's 99.9th percentile of |a|".

**10. The common-sense table (the analogue of the instruments spec's §11; this spec has none).**
- Where: `metrics.json vocab`, `signatures.npz`.
- Looked at: min, 0.1th percentile, median, 99.9th percentile, max and the count of non-finite values for every array in `signatures.npz`; the vocabulary record.
- Expected and found:

| quantity | expected | found | in range |
|---|---|---|---|
| non-finite values, all 37 arrays | 0 | 0; valid 352,256 of 352,256 | yes |
| excluded ids | non-special = zero-count + top + sampling | 100,256 = 8,305 + 999 + 90,952; the 1,000th id of the top occurs 5,371 times; 1 special id among the top 1,000; sampled ids 5 to 100,255 | yes |
| zero-count share | a few percent of a 100k vocabulary over 20.6M tokens | 8.3 percent | yes |
| E′ (two independent sets) | near 0 | sd 0.00125, range −0.035 to 0.055 | yes |
| T′, U′ | chance (K − 1) / (N − 1) = 0.0156 | medians 0.01561 and 0.01565 | yes |
| share of natural tokens with \|a\| > s | at most 0.001 | median 0.00066, max 0.0059 | yes |
| R_nat | a few percent of a 99.9th percentile | median 0.054, max 0.60 | yes |
| s | positive, heavy-tailed | 0.0335 to 199.5, median 0.447 | yes |
| E | two-sided | −1.86 to 1.88; 1,336 above 0.2, 1,237 below −0.2 | yes |
| F | near 1 | median 1.54, max 28.6 | above 1 for the median neuron: finding 3 |
| T | a line of 0.10 with room | median 0.627, 0.1th percentile 0.136 | no room (errata M-h) |

- Also: RESULTS 2 gives "layers 10 to 15 (100 to 171 per layer)"; the counts at layers 10 to 15 are 160, 153, 157, 171, 152, 121, and 100 is layer 9.
- Matters: the range slip in RESULTS 2 is a one-number fix.

**11. The document separator is the BOS id, so "a separator acts as a window start" is expected.**
- Where: RESULTS 15, K13, discovery pattern 9.
- Looked at: `metrics.json bos` and `bank.bos_id`; `marked_id` of the `<|endoftext|>` contexts of L09N9160+.
- Found: both are 100257; the corpus separates documents with the same token the harvest prepends as BOS.
- What this means: after an in-window separator the model sees the token that starts every training window it has seen. Neurons tied to the window start firing there is the expected outcome, not a separate finding.
- Matters: RESULTS 15 should say the separator and the BOS are one token.

**12. NEXT.md's reason for not re-running cites a check that does not exist.**
- Where: `NEXT.md` "Not queued: ... (the 1,336 and the 0.5 percent reproduce under two seeds in the read)".
- Looked at: READ items 8 and 11 and the read's stated method.
- Found: the read's seeds 1 and 2 are bootstrap seeds for the R2 and R3 intervals; no second set of sequences was drawn and no count was recomputed under another seed. The count is a deterministic function of the one bank. The real argument is the null: E′ between two independent sets has sd 0.00125, and 73 neurons lie within 3 sd of the 0.2 line, so a fresh draw would move the count by at most a few tens.
- Matters: NEXT.md's sentence should cite the null's spread, not the read.

## Bottom line

A careful person would rewrite RESULTS 8 (and K8 and the Decision's "track distance from the start of the window"): F ≥ 3 mostly marks deep neurons whose activity on rare-token sequences falls after position 4 to 0.29 of their natural level while positions 0 to 3 stay at it (median 0.97), and the window-start kind is about 18 of the 300 banked members. They would replace "gibberish" and "non-language-like input" in RESULTS 7 and the Decision with "sequences of rare tokens" (the median drawn id occurs about 20 times in 20.6M tokens) and add that rarity and incoherence are not separated. In RESULTS 3 they would drop "575 heads copy positively" (56 percent, against 52 percent among heads that do not attend to the target) and the "positive copying" label for three of the eight ablated heads, whose scores sit inside that noise. They would delete "which a role-reading reader calls mixed in 55 of 60 cases" from the Decision, since the sets hold a median 2 flagged repeats of 12 and 55 percent of the earlier copies are outside the excerpt, and replace "about two thirds read repeats" with the measured share (about half of the R < 0.3 kind reach a repeat rate of 0.20). Smaller fixes: regenerate the figure with R4 cancelled, correct the layer range in RESULTS 2, say in RESULTS 15 that the separator is the BOS token, and fix NEXT.md's seed sentence.

## Not checked

- The per-pole q999 of all 352,256 neurons and the induction count under a pole-matched scale (the harvest bank is not on disk; finding 9 uses 180 neurons).
- The exact top-1,000 list (`tokens.npy` is not on disk); finding 1 uses an approximate count over 72 percent of the corpus.
- The R4 audit join and `inputs/audit_poles.json`.
- The token-detector, previous-token and negative-excess families' contexts; unexpected_x has none.
- Natural-text activity by position (not banked), which would say whether natural text also shows the early excess of finding 3.
- The known-activation and identity values beyond `metrics.json`; the ablation passes beyond the banked E_abl, E_rand and E_neg.
- The job code beyond the indexing paths named in finding 2.
- The literature.
