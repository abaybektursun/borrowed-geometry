# Plan: the public walkthrough, second edition

Written 2026-11-08 by the head (Fable) at the user's request: step back, communicate the science to the world in plain
technical English with interactive pictures, and drop every internal term. This file is the brief for the builders and
the checker. The current site is the `gh-pages` branch (index 7,565 words plus seven picture pages), published at
https://abaybektursun.github.io/already-clean-audit/.

## 1. What the site must say

**The frame.** A trained language model is a few billion numbers. Some of them form neurons: units that switch on for
some inputs and stay off for others. For a decade the question asked of them was anatomical: at the end of training,
what does each one respond to? This site asks the developmental question. We kept sixteen snapshots of a
seven-billion-parameter model, OLMo-3, from its random start to the end of its first training stage, and looked at the
same neurons at every one. Most end up with one recognizable job. We asked when the job appears, whether anything
foretells it, what changing the training data does to it, and, once the model is later taught mathematics, where that
new skill is stored.

**The spine.** Our baselines kept winning, and that is the finding. A stranger's contexts name a neuron better than its
own future does; the gradient does not point at the neuron that is about to win; the weights do not jump when the job
appears; the most-changed neurons do not carry the math skill, a random sample of everything does; and one study's
control ran backwards, so we set the study aside. Each of these is one picture and one sentence.

**The voice.** One idea per section. One picture per idea. The sentence under the picture says what the picture shows;
the number lives in the picture, not in the prose. Say what would have refuted each claim and what the control did. No
analogies, no metaphors, no invented words. Short sentences.

## 2. Vocabulary: internal word, public word

| never on the site | write instead |
|---|---|
| gate, check passed/failed as a noun | "the test's own check"; "the study failed its own check and is set aside" |
| null, null baseline | chance level; the baseline; a random control |
| DOES NOT COUNT, VOID | "set aside: its own check failed" |
| pole | a neuron's positive side or negative side (explain once, then "side") |
| freeze half, test half | the half we used to set the rules; the held-out half |
| card, lane, executor, head, worker, arm, S3/S4, k_rec, H_local and every hypothesis code | nothing; describe the thing |
| readout, verdict, label | measurement; result |
| zero ablation | switching the neuron off |
| transplant (noun) | copying the changed weights into the original model |
| DARE | a random sample of the change, scaled up to the full size |
| residual stream | the shared vector every layer reads from and adds to (explain once) |
| MATH-500, GSM8K | 500 competition math problems; 1,319 grade-school word problems (name the sets once, in a footnote) |
| Spearman ρ, Wilson interval, bootstrap | rank agreement (give the number); the range consistent with the data, drawn as a band |
| top-50 slot, pole shift | the fifty inputs a neuron responds to most; how many of them changed |
| birth, carrier | keep both; define once with the births picture |

A script scans the built site for the left column and fails the build on any hit.

## 3. Pages and pictures

Front page, at most 1,800 words, five parts. Existing pictures are kept; six are new.

| part | sentence the picture must make true | picture | data (all in the public repo unless noted) |
|---|---|---|---|
| 1. Most neurons have one job, and the jobs are born | "Drag through training and watch a job appear." | existing: neuron across training (hero), top contexts, groups, births, judge, explanation test, one job | as now |
| 2a. The weights do not jump | "At the moment a job appears, the neuron's input weights change less than a comparison neuron's." | NEW F11: 67 paired dots, real against comparison, median with its band | `studies/next/n1/verdict_n1.json`, `n1/read_n1/fragility.json`, `n1/banks` |
| 2b. The gradient does not point | "In full precision the prediction of switching a neuron off is nearly perfect (0.96). In half precision it is noise (0.10)." | NEW F9: scatter of 284 predictions against measurements; a precision toggle collapses it; hover shows the neuron and its text | `studies/next/n2v/verdict_n2v.json`, `n2v/banks`, `n2v/read_n2v/r1_recount.json`; bf16 points from `studies/next/n12` |
| 2c. You can see it coming, and so can a stranger | "The future carrier is in the top ten 59 % of the time. A stranger's future contexts put their neuron in the top ten 76 % of the time." | NEW F10: pick a birth; the 22,016 neurons ranked; the carrier's rank; then the stranger's; a slider over vocabulary breadth closes the gap | `studies/next/m2/verdict_m2.json`, `m2/births.json`, `m2/banks` |
| 2d. What changing the data does | "100 billion tokens with no code or math move a neuron's fifty favorites by less than one slot." | NEW F12: three distributions of slot shifts (0 %, 40 %, 65 % code and math) | `studies/next/m1/verdict_m1.json`, `m1/banks` |
| 3. Where a later skill lives | "Copy the 1 % of neurons that changed most and you get almost nothing. Copy a random 0.1 % of all the changed numbers, scaled up a thousandfold, and you get most of the skill." | NEW F8: a chooser of what to copy (most-changed 0.1/0.3/1/3 %, random same-energy neurons, random 0.1 % of everything scaled, all MLP, attention only); the accuracy bar fills to the measured value; three example problems with the model's answers under each choice | `studies/next/n13/verdict_n13.json`; per-problem answers in `results/next_n13/s5-01/banks/` on S3 (fetch the JSON once, a few MB) |
| 4. What we got wrong, and how we know | "Equal size in the weights is not equal effect on the model. We set this study aside." | NEW F13: per layer, the loss cost of a neuron's own direction against a random direction of equal size, and how much each moved the shared vector | `studies/next/n6/banks/L2a-01/edits.jsonl`, `n6/banks/L2a-01/metrics.json` |
| 5. How to read this | predictions written before the data; a second model re-derived every number; every number links to its file; the lab notebook | links, no picture | `studies/next/20_ABSTRACT.md`, `20_ABSTRACT_CHECK.md`, `00_INDEX.md` |

Appendix pages: the lab notebook (the current "What happened next" text moved verbatim, dated), a one-page method note,
a glossary of the ten words we keep.

## 4. Production

1. **Data scripts** (Opus workers, zero GPU; one small S3 fetch for the N13 answers): one script per new picture writes
   `data.js` from the banked files and embeds the sha256 of each input. Scripts live beside the page under
   `studies/already-clean/walkthrough/<page>/`.
2. **Pictures** (one worker per page, own worktree, one writer per file): plain HTML, CSS and JavaScript as the existing
   seven pages; no framework; phone width works; every picture has a caption that states the sentence from §3 and a
   "data" link to the file.
3. **Prose** (the head writes it): the front page, part by part, from §1 and §3; the lab notebook moved, not rewritten.
4. **Check** (a fresh Opus reader, as for the abstract): every number on the site against its file; every sentence under
   a picture against the picture's data; the vocabulary scan; a read on a phone.
5. **Publish**: build to the `gh-pages` branch, push to the public repo and to borrowed-geometry. The source stays under
   `studies/already-clean/walkthrough/`.

Order: 1 and 2 in parallel (two workers at a time), then 3, then 4, then 5. Nothing here needs a GPU.

## 5. What is cut from the current front page

The chronology ("What happened next, 24 October to 4 November") moves to the notebook page. The rule tables, the
hypothesis codes, the amendment numbers and the per-run records stay in the repository and are linked, not shown. The
front page keeps every existing picture and loses about five thousand words.
