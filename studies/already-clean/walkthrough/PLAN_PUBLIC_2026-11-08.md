# Plan: the public walkthrough, second edition

Written 2026-11-08 by the head (Fable) at the user's request: step back, communicate the science to the world in plain
technical English with interactive pictures, drop every internal term, and organize the article in time order: what we
tested first, what we saw, what we decided and why, and what question that opened. Revised the same day after the user's
second instruction (chronology is the structure, not an appendix). This file is the brief for the builders and the
checker. The current site is the `gh-pages` branch (index 7,565 words plus seven picture pages), published at
https://abaybektursun.github.io/already-clean-audit/.

## 1. What the site must say

**The frame.** A trained language model is a few billion numbers. Some of them form neurons: units that switch on for
some inputs and stay off for others. For a decade the question asked of them was anatomical: at the end of training,
what does each one respond to? This site asks the developmental question. We kept sixteen snapshots of a
seven-billion-parameter model, OLMo-3, from its random start to the end of its first training stage, and looked at the
same neurons at every one. Most end up with one recognizable job. We asked when the job appears, whether anything
foretells it, what changing the training data does to it, and, once the model is later taught mathematics, where that
new skill is stored.

**The spine is the sequence of decisions.** Every chapter has the same five parts, in this order and in this voice: the
question we had at that moment; what we did to answer it; what we saw (the picture, with the number in it); what we
decided and why; the question that decision opened. Our baselines kept winning, and each time that changed the next
question. The reader should finish knowing not just the results but why each experiment followed the one before it.

**The voice.** One idea per paragraph. One picture per chapter, two at most. The sentence under the picture says what the
picture shows; the number lives in the picture. Say what would have refuted each claim and what the control did. No
analogies, no metaphors, no invented words. Short sentences. Dates are given once per chapter, as "24 October".

## 2. Vocabulary: internal word, public word

| never on the site | write instead |
|---|---|
| gate, check passed/failed as a noun | "the test's own check"; "the study failed its own check and is set aside" |
| null, null baseline | chance level; the baseline; a random control |
| DOES NOT COUNT, and the internal label for a cancelled run | "set aside: its own check failed" |
| pole | a neuron's positive side or negative side (explain once, then "side") |
| freeze half, test half | the half we used to set the rules; the held-out half |
| card, lane, executor, head, worker, arm, S3/S4, k_rec, H_local and every hypothesis code, amendment numbers | nothing; describe the thing |
| readout, verdict, label | measurement; result |
| zero ablation | switching the neuron off |
| transplant (noun) | copying the changed weights into the original model |
| DARE | a random sample of the change, scaled up to the full size |
| residual stream | the shared vector every layer reads from and adds to (explain once) |
| MATH-500, GSM8K | 500 competition math problems; 1,319 grade-school word problems (name the sets once, in a footnote) |
| Spearman ρ, Wilson interval, bootstrap | rank agreement (give the number); the range consistent with the data, drawn as a band |
| top-50 slot | the fifty inputs a neuron responds to most |
| birth, carrier, job, group, top contexts | keep; define each once where it first appears |

A script scans the built site for the left column and fails the build on any hit.

## 3a. Fundamentals: the mechanisms, shown exactly

Every chapter rests on a handful of operations. Each gets one mechanism picture, built from real numbers in the banks,
drawn with the true shapes, and described in the exact terms of the computation. No analogy, no renaming, no
abstraction. The builder reads the operation from the code that ran (`infra/pg/`, `infra/aws_pg/jobs/`) and from the
spec's definition, and the caption states it as a formula and as a sentence. Chapters link to these pictures where a
term first appears; a reader who already knows the operation skips them.

| id | mechanism | what the picture shows, exactly | source of the exact definition |
|---|---|---|---|
| M1 | the model and a snapshot | 32 layers; in each, attention then an MLP; a vector of 4,096 numbers per token that every layer reads and adds to. A snapshot is the weights saved at one training step; the sixteen steps and their token counts, from the existing slider | the model config in the repo; `studies/next/README.md` |
| M2 | a neuron | in one layer's MLP, neuron i owns one row of each input matrix and one column of the output matrix, with the true sizes (4,096 by 11,008). Its activation at a token is the exact SwiGLU expression the model computes; it adds activation times its output column to the shared vector. Hover a token in a real sentence: the activation value, the row and the column light up | `infra/pg/` code that reads activations; the OLMo-3 architecture file |
| M3 | top contexts | run the model over the fixed corpus; at every token record this neuron's activation; keep the fifty largest with their surrounding text (and separately the fifty most negative). The picture fills the list as documents stream past, with the real texts | the top-contexts job; `studies/already-clean/` |
| M4 | groups and the judge | the fifty contexts sorted into groups by shared content; what the judge was asked, word for word; the control the judge had to pass | the existing judge page; the already-clean runbook |
| M5 | a birth | for a group, the earliest snapshot at which its contexts are among the neuron's fifty; the rule exactly, applied on screen to one neuron as the slider moves | the births page; the dating rule in the already-clean runbook |
| M6 | switching a neuron off | set the activation to zero at every token; run the model over W windows of 2,048 tokens; the difference in loss, in nats per token, averaged. Show one window token by token: the loss before, after, and the difference | `infra/aws_pg/jobs/` N12 and N2V scorers; `07_PICKS/N2V_SPEC.md` §2 |
| M7 | the gradient prediction | the first-order estimate of that difference: activation times the derivative of the loss with respect to the activation, summed over tokens; the same number computed in 16-bit and in 32-bit on one window, side by side | `N2V_SPEC.md` §2; `n2v/READ_n2v.md` |
| M8 | copying changed weights | the change is the RL weights minus the original weights, matrix by matrix; a selection picks entries (whole neurons, or random single entries); the original plus the selected change is scored on 500 problems. Show one matrix's change as a heat map with each selection overlaid, and the resulting accuracy | `07_PICKS/N13_SPEC.md` §2; `infra/aws_pg/jobs/` N13 arms |
| M9 | a scaled random sample | keep each entry with probability q and multiply the kept ones by 1/q; show why the expected value equals the full change, and the sum of squares that grows by 1/q | `N13_SPEC.md`, the DARE arm definition |
| M10 | equal energy | the sum of squared changes over a selection; two selections with equal sums drawn side by side | `N13_SPEC.md`, the energy-matched arms |
| M11 | an edit along a direction | add c times a unit vector to a neuron's output column: its own direction, or a random one; the change this makes to the shared vector, measured as the spec defines it; the loss difference over the eval windows | `07_PICKS/N6_SPEC.md` §2; `n6/banks/L2a-01/edits.jsonl` fields |
| M12 | the checks every study ran | a known number reproduced before anything new is trusted; a positive control that must order correctly; a control that must land at chance; predictions written before the data; a second model re-deriving every number | `studies/next/README.md`; `20_ABSTRACT_CHECK.md` |

**UI and UX rules for every picture.** One stylesheet for the whole site; the same type, colours and spacing on every
page. Hover shows the exact value; drag moves through snapshots; a toggle switches one condition. Every picture loads
from its own `data.js`, works without a network, and fits a phone screen. Nothing decorative: every mark is a datum or a
label. The caption under each picture is one sentence that states what is shown, and a "data" link names the file.

## 3. The chapters, in time order

Each chapter is written in the five parts of §1. Sources for the decisions: `studies/next/JOURNAL.md` (dated entries),
each study's JOURNAL.md and STATE.md, and the current site's "What happened next" section for October.

| # | when | the question at that moment | what we did | what we saw (picture) | the decision and why | the question it opened |
|---|---|---|---|---|---|---|
| 1 | October | Does "most neurons have one job" hold, and did it grow that way? | Sorted one neuron's fifty strongest inputs into groups; had a judge name each group and tested the judge against a control; dated when each group appears across the sixteen snapshots | existing pictures: one neuron across training (hero), top contexts, groups, births, judge, the explanation test, how many have one job | The claim holds for most neurons; later groups mostly grow from earlier ones | What is the moment a group appears made of? |
| 2 | 24 October to 4 November | Is the growth in the text or in the wiring? Are the always-on neurons an artifact? Do the tools work? | The training-point test; looked at input weights; switched the old group's inputs off; excluded the always-on neurons; checked the normalization step and another model; checked the tools against a known edit | existing text, condensed to one screen; one small picture of the always-on neurons | The tools pass their checks; the growth is real; the always-on neurons are set aside from every later count | Six questions were left; which first? |
| 3 | 5 November | Which questions are worth the money? | One night of inventory, reading and scoring; a critic argued against each idea; a known number was reproduced on the cloud machine before anything new was trusted | a short list, no picture | Chosen in this order: does the data mix move a neuron's favorites; can the carrier be named early; does the gradient foretell it; do the weights move at the birth; where does a later skill live; does an older neuron cost more to edit. Chosen by expected information per GPU-hour; every one pre-registered with the observation that would refute it | — |
| 4 | 5 November | Does changing the training data move what a neuron responds to? | Compared the same neurons' fifty favorites after 100 billion tokens of three data mixes | NEW F12: three distributions of how many of the fifty changed, for 0 %, 40 % and 65 % code and math | The favorites move, by less than one slot of fifty, in the direction and roughly the amount the mix predicts. They are stable enough to be the object of the birth studies | Can you tell which neuron will take a new job before it does? |
| 5 | 5 to 6 November | Can the carrier be named one snapshot early? | Scored all 22,016 neurons on how they respond to the future group's contexts one snapshot before the birth; five attempts failed their own checks before the sixth ran clean | NEW F10: pick a birth; the ranking; the carrier's rank (top ten in 59 %); then a stranger's future contexts rank their neuron higher (76 %); a slider over vocabulary breadth closes the gap | Naming works, but a random stranger's contexts work better, and the difference is how many distinct words the contexts contain. The score measures vocabulary breadth, not the job. So the carrier is not special in its response one snapshot early | Is it special in its gradient, or in its weights? |
| 6 | 6 November | Does the training gradient one snapshot earlier point at the future carrier? | Built a gradient prediction of what switching a neuron off does; it had to agree with the real switch-off before its answer could count | NEW F9, first state: the prediction against the measurement in half precision, agreement 0.10 | The instrument failed its own check: in the precision these tools usually run in, the prediction is noise. Its answers were set aside unread. We rebuilt it in full precision, in a forward mode that fits the memory | Does the full-precision instrument work? |
| 7 | 6 to 7 November | Do the weights move at the birth? | For 67 births, compared the change in the carrier's input weights with a comparison neuron's dated alike | NEW F11: 67 paired dots and the median with its band | The carrier's weights change less, not more. The birth is in the activations, not in the weights. The margin is two births, so this is held lightly | What does the gradient say, now that the instrument works? |
| 8 | 7 November | Does the gradient foretell the carrier? | Ran the full-precision instrument on 284 switch-offs, then re-read the gradient question | NEW F9, second state: the toggle to full precision; agreement 0.96; hover shows the neuron and its text | The instrument works. The carrier wins by its own rise; the gradient one snapshot earlier does not single it out | Where does a skill learned after pre-training live? |
| 9 | 5 to 8 November, alongside the above | When the finished model is taught mathematics, is the gain in a few neurons? | Copied parts of the change into the original model and scored 500 competition problems: the most-changed 0.1 to 3 % of neurons; random neurons of equal energy; a random 0.1 % of all changed numbers scaled up a thousandfold; all MLP; attention only; the model minus its most-changed neurons. Three days of runs, each checked against a known number first | NEW F8: the chooser; the accuracy bar fills to the measured value; three example problems with the model's answers | The most-changed neurons carry almost nothing (57.6 to 63.8 against 57.2); the random sample carries most of it (85.2 of 92.0). The gain is spread across the network. We withdrew the plan to edit models by picking their most-changed neurons | Is the spread-out change low-rank? (the next study, not yet run) |
| 10 | 6 to 8 November | Does an older neuron cost more to edit than a younger one? | Edited along a neuron's own direction against a random direction of equal size, 21 pairs on the half used to set the rules; a control pair in eight layers had to order correctly first | NEW F13: per layer, the loss cost of the two edits and how much each moved the shared vector | The control ran backwards: the random edit moved the model 1.3 to 2.5 times more. Equal size in the weights is not equal effect. The noise also exceeded the effect. We set the study aside and did not run its second half | Match controls on effect, not on size (a rule, not a question) |
| 11 | 8 November | What do we know? | Wrote the abstract; a second model re-derived every number from the files, four times | the evidence table as a linked list | Five results stand, one study is set aside | The rank test; and whether a model can choose a weight edit by reasoning about what the neurons do, against the random control that beat us |

## 4. Pictures and their data

| picture | chapter | the sentence it must make true | data (public repo paths) |
|---|---|---|---|
| existing seven | 1, 2 | as now | as now |
| F12 | 4 | "100 billion tokens with no code or math move a neuron's fifty favorites by less than one slot." | `studies/next/m1/verdict_m1.json`, `m1/banks` |
| F10 | 5 | "The future carrier is in the top ten 59 % of the time. A stranger's future contexts put their neuron in the top ten 76 % of the time." | `studies/next/m2/verdict_m2.json`, `m2/births.json`, `m2/banks` |
| F9 | 6, 8 | "In half precision the prediction is noise (0.10). In full precision it is nearly exact (0.96)." | `studies/next/n12` (half precision), `studies/next/n2v/verdict_n2v.json`, `n2v/banks`, `n2v/read_n2v/r1_recount.json` |
| F11 | 7 | "At the moment a job appears, the neuron's input weights change less than a comparison neuron's." | `studies/next/n1/verdict_n1.json`, `n1/read_n1/fragility.json`, `n1/banks` |
| F8 | 9 | "Copy the 1 % of neurons that changed most and you get almost nothing. Copy a random 0.1 % of all the changed numbers, scaled up a thousandfold, and you get most of the skill." | `studies/next/n13/verdict_n13.json`; per-problem answers in `results/next_n13/s5-01/banks/` on S3 (one small fetch) |
| F13 | 10 | "Equal size in the weights is not equal effect on the model." | `studies/next/n6/banks/L2a-01/edits.jsonl`, `metrics.json` |

Every picture carries a caption with its sentence and a "data" link to the file. Every number on the page is in a
picture or a table, never only in prose.

## 5. Production

1. **Data scripts** (Opus workers, zero GPU; one small S3 fetch for the N13 answers): one script per new picture writes
   `data.js` from the banked files and embeds the sha256 of each input, beside the page under
   `studies/already-clean/walkthrough/<page>/`.
2. **Pictures** (one worker per page, own worktree, one writer per file): plain HTML, CSS and JavaScript like the existing
   pages; no framework; phone width works.
3. **Prose** (the head writes it): the eleven chapters from §3, at most 2,500 words in all; the October chapters are the
   current text condensed, not rewritten in meaning; the "What happened next" chronology is folded into chapter 2, and
   its full text stays on a notebook page, dated, unchanged.
4. **Check** (a fresh Opus reader, as for the abstract): every number against its file; every caption against its
   picture's data; every "we decided because" against the dated journal entry; the vocabulary scan; a read on a phone.
5. **Publish**: build to `gh-pages`, push to the public repo and to borrowed-geometry. Source stays under
   `studies/already-clean/walkthrough/`.

Order: 1 and 2 in parallel (two workers at a time), then 3, then 4, then 5. Nothing here needs a GPU.

## 6. What is cut from the current front page

Rule tables, hypothesis codes, amendment numbers, per-run records and instance ids: kept in the repository, linked, not
shown. The chronology stays, as the structure, cut from about 7,500 words to about 2,500.
