# Adoption decisions from research pass 2 (Fable, 2026-11-09)

Source table: `studies/bytegraft/research_pass_2026-11-09.md` (pass 2), and the offline read of the stored `decode` rows behind
openings O9 to O12 (`openings_2026-11-09.md`; `results/look2_first_errors/tables.json`). "Adopt now" (B1 to B8) goes into `SPEC.md`
and round 1; the code agent writes it there. "Later" (M1 to M5) waits for the round named. "Noted" is recorded in `LIT_surgery.md`
§9 or in pass 2 §2 and not acted on. The letters are B and M because A and L are taken by `adoptions_2026-11-08.md`.

## The state of the field, in one paragraph

On 2026-11-07 the wsp repository's Track A showed an agent-written weight change that gives a model a capability it lacked. A Claude
Opus agent wrote an exact 1-to-12-digit adder as 10 new layers, 980,273 non-zero weights, into Qwen2.5-0.5B: 27.4% to 100% on 960
hidden problems, perplexity ratio 1.0008, no gradient arm (`research_pass_2026-11-09.md` §2, from wsp
`experiments/llm/results_o60.json` and `final_log.txt`). So the sentence "None installs a skill the model did not have" of 2026-11-08
(`adoptions_2026-11-08.md`) no longer holds without qualification. W1 restated: an agent-written change to the existing weights of a
trained model that installs a skill a later checkpoint of the same model learned, smaller than a gradient fit and than the learned mask
at equal accuracy, with ordinary text intact. That is still open. o60 adds layers, builds a designed algorithm, has no gradient
comparison, and its last layer sets the output by itself (pass 2 §2, from wsp `EXPLANATION.md` group 13).

## Adopt now (into `SPEC.md` and round 1)

| # | what | from | cost | why it matters here |
|---|---|---|---|---|
| B1 | The deciding row is the first divergence: the row that predicts S's first wrong answer byte j* (SPEC C51), for every per-item instrument. Test: the deciding-row check and Y34 at that row. | Zhou 2605.07284; Deiseroth et al. 2311.01544 (`research_pass_2026-11-09.md` §1, §5); the coordinator's offline read, O9 | none beyond the forced-prefix pass | S's first wrong byte is C49's byte (the first gold byte that is not a space) on 127 of the 350 items F gets right and S wrong, 36.3% (`results/look2_first_errors/tables.json`, `at_first_error.all`). On 222 of the other 223, S already ranks C49's byte first, so the instruments read a row S gets right (O9). Zhou reads only the first divergence; there the late layers added +2.44 logits toward the tuned token after the tuned upstream state against +0.76 after the base state (pass 2 §5). |
| B2 | The forced first divergence read: S generates each item it gets wrong with its first, first two and first three wrong bytes forced to the gold byte, then free; count of items completed. Y37: at least 35% of the 350 complete with one forced byte; refuted below 15%. | Meng et al. 2603.22446 (cross-sampling); Zhou 2605.07284 (forced-token continuation) (`research_pass_2026-11-09.md` §1, §5) | about 2,500 `decode` items (the 830 items of the ten generation tasks that S gets wrong, `tables.json` `per_task`, three reads), about 9 minutes of one L40S at 0.22 s per item (SPEC §16) | At j* the gold byte is S's second choice on 63.7% of the 350 and in its top three on 81.4% (`tables.json`, `at_first_error.all`). If one forced byte completes most items, S's shortfall is one decision per item and a patch aimed at that row can install the skill; below 15%, a patch must act at several rows. Meng: drawing the RL model's token at high-divergence positions took AIME24 from 8.23 to over 25 with 3.86% of tokens; Zhou: forcing the descendant's token at the first divergence gave GSM8K suffix accuracy 74.9% against 71.7% (n = 1,120) (pass 2 §1, §5). |
| B3 | Per item, the count of answer positions where S's teacher-forced argmax differs from gold (Deiseroth's divergent tokens, SDT), in the same read as B2. | Deiseroth et al. 2311.01544 (`research_pass_2026-11-09.md` §1, §5) | none beyond B2's read | Separates items S gets wrong at one row from items wrong at many. The stored `decode` rows cannot give it: their per-byte reads after j* are taken on S's own output, not on the gold prefix (`infra/pg/bytegraft_score.py`, `byte_reads`). Deiseroth's first divergent token told pruning the lowest weights from random pruning where perplexity did not (Fig. 2; pass 2 §5). |
| B4 | The margin at the deciding row: the gold byte's folded logit minus the folded logit of the byte S wrote, and S's top-two margin, in every per-item instrument's record; items whose margin is under the largest logit change of A1's one-ulp state are flagged. | Du et al. 2609.26621 (`research_pass_2026-11-09.md` §1 failure mode 4, §5) | free at each instrument's deciding row; A1's largest logit change is one more output of A1's read | Divergence at a near tie is unstable under rounding: the top-two margin at the first divergence had median about 1e-5 on diverged prompts against about 5.9 on agreeing ones (TinyLlama-1.1B, GSM8K, n = 100; Du Fig. 1a; pass 2 §1). Here the log-odds gap between S's byte and the gold byte at j* is under 1 nat on 48.6% of the 350 (`tables.json`, `at_first_error.all`). The margin is the quantity a patch has to turn. |
| B5 | `decode_strict` printed beside `decode` for every entry in every table, and the share of an entry's correct items whose next bytes stop (stop class or closing quote) against the same share for F. | Yang et al. 2502.11177 (`research_pass_2026-11-09.md` §1 failure mode 3, §5) | free where `decode_strict` is saved beside `decode` (SPEC `decode_strict` row); the stop share is counting | `decode` stops at the gold length ("Correct if L bytes are generated and equal gold", SPEC `decode` row), so this is the read that shows a patch writing gold bytes without the skill's stop. Stopping at the gold length scored FT-M 1.000 against 0.202 with a natural stop (Llama-3-8B, Yang Table 6; pass 2 §1). |
| B6 | The deciding byte's class per item (letter, space, quote, stop, other), and its share that is not a letter; above 10% the rule is revisited with Zhou's "first content-bearing disagreement". | Lin et al. 2312.01552; Zhou 2605.07284 (`research_pass_2026-11-09.md` §1 failure mode 1, §5) | free: one byte per item | 77.7% of Llama-2 chat tokens are the base model's top choice and the shifted ones are mostly style tokens such as "Thank", "Hello", "However" (Lin §2.2; pass 2 §1). If Bolmo's first divergence often falls on a space, quote or stop byte, the deciding row reads format, not the edit. |
| B7 | Per tensor, the count of entries of Δ with \|Δ\| ≤ 1e-5 and the count that are bit-equal, one line in stage A. | Mukherjee et al. 2505.11711 (`research_pass_2026-11-09.md` §3, §5) | free: one pass over the two checkpoints' tensors | 68.5% to 96.0% of entries were unchanged within 1e-5 after RL, 6% to 15% after SFT (Table 1; pass 2 §3). Stage 2 trained every parameter with AdamW on 39.3B tokens (`RESEARCH_bolmo.md` Q1), so the expected count is near zero; a large count would bound which mask sizes mean anything. |
| B8 | W1 restated as above, with wsp Track A o60 cited as the nearest prior result, in SPEC §2.2 (the code agent writes it there). | mfaseehuddin/wsp Track A, `experiments/llm/results_o60.json`, 2026-11-07 (`research_pass_2026-11-09.md` §2, §5) | none: a claim change, not a measurement | The claim as written on 2026-11-08 is contradicted on the count by o60 (27.4% to 100% on 960 hidden problems, pass 2 §2). The restatement says what is still open: a change to existing weights, a skill another checkpoint learned, a gradient comparison at equal accuracy. |

## Later

| # | what | from |
|---|---|---|
| M1 | A random later divergence as the comparison for the first, on the same items, through the instruments' `offset=`. Round 3. | Zhou 2605.07284: random later disagreements from the same rollouts keep 56% of the first-divergence interaction (Table 8; pass 2 §1) |
| M2 | The copy of the parallel part and of the orthogonal part of Δ(n) separately, on the 300 top copy-effect neurons, against A4's fit; two entries with no fit. Stage B. | Fang et al. 2503.05320 (NeuroMerging): on T5-Large the orthogonal part alone gave 58.8 against 58.7 for the fine-tuned models, the parallel part alone 51.9 (Table 6; pass 2 §3) |
| M3 | KL(F ‖ θ) on the edited positions against the copied positions, for the best patch and a random patch of the same N. Round 3. | Mondorf, Wold, Plank 2410.01434: the copy circuit's faithfulness on swap was 0.64 over all output tokens and 0.01 on the differing tokens (§4.3.1; pass 2 §1) |
| M4 | The word-recovery read at the edited word's last position, S against F. Round 3. | Yang et al. 2603.10771: a logit-lens read at each character position recovered the word's token, maximum recovery 57.7 to 96.8 across three instruct models (Table 1; pass 2 §3) |
| M5 | Function vectors of the 12 tasks in F as a predictor of transfer between tasks. Round 4. | Liu et al. 2604.08510: function vectors predicted held-out composite trajectories at R² .68 to .84 (pass 2 §3) |

## Noted, not acted on

Hou, Hu, Zhang, SubTokenTest 2601.09089 (nothing beyond adoption L6, the per-layer probe for the third letter). The other §2 items of
pass 2: edits that unlock or redirect what the model already has (XLRA's training phase, Deep Gains, ajaygrover, HomoHabilis Exp 10),
and work that writes networks from zero, repairs small RL policies, reads weights or builds a test set (Cenrax, csinva, wsp Track D,
oumi-ai weights-lab, Butkeraites). Pass 2 marks none of them as installing a new skill in a trained language model.

## Corrections to `LIT_surgery.md` (from pass 2, §2 and §5)

- §8.5 and item 3 of "Answer in 5 lines" (no LLM-written edit adds a skill) are superseded on the count by wsp Track A o60; none
  changes existing weights to install a skill a later checkpoint learned. Tagged in place on 2026-11-09, old text kept.
- §9's wsp README row ("results pending") is out of date: o60's results were committed on 2026-11-07. Tagged in place.

## Research pass 3 (`research_pass_2026-11-09b.md`): the coordinator's decisions, 2026-11-09

Ten proposals. Three go into stage A now, small; the rest are recorded with when they are decided. The proposal numbers are the pass's.

### Adopt now (into stage A)

| # | what | from | cost | why it matters here |
|---|---|---|---|---|
| B9 | Proposal 1, verified recall. In every A18 record (each layer, each target, deciding-row and every-row variants), beside Spearman: the exact ablations needed, taken in attribution order, to recover the exact top 10 and the exact top 20 neurons by \|change\|, and the least-squares slope of the exact change on the attribution. Recorded only; the 0.7 rule on Spearman stays the offer rule. | Kramár et al. 2403.00745 (AtP\*); Syed et al. 2310.10348 (pass 3 §A) | none: A18 ablates every neuron already | An editor uses attribution to rank and then verifies, so the cost of verifying is the number that matters; Syed et al. report a slope near 0.5, which a rank check passes. |
| B10 | Proposal 3, guards on the every-row sum. `attribution(rows="all")` also returns per neuron the cancellation ratio \|Σ_r A_r\| / Σ_r \|A_r\| and row 0's share of Σ_r \|A_r\|. In A18's every-row read, the top 20 neurons by exact every-row change are ablated twice more, at rows 1 onward only and at row 0 only, recorded; `ablate_effect` takes `rows="all_but_first"` and `rows="first"`. | pass 3 §A answer (3); Sun et al. 2402.17762; Yu et al. 2411.07191 | 40 forwards per checked layer | No paper read tests a neuron's attribution summed over positions against zeroing it at every position; the sum can hide rows that cancel, and the BOS row may carry a massive activation. |
| B11 | Proposal 5, the body swap split into attention and MLP (SPEC C62, Y42, opening O17). Two `decode` reads on the 1,200 published items, as A17's reads are made: S with F's body attention tensors only, and S with F's body MLP tensors only, each norm with the sublayer whose output it normalises. After A3. | Jobanputra et al. 2505.21785; Feucht et al. 2504.03022; Ding, "Weight-Space Programming at Scale" (pass 3 §B, §D) | 2,400 `decode` items | The patch is restricted to MLP neurons; if the attention-only swap reaches half the body's gain, that restriction comes back to the coordinator before round 2. |

### Later

| # | what | when it is decided | from |
|---|---|---|---|
| M6 | Proposal 2: RelP's rules and the temperature-2 softmax backward, scored against the same exact ablations. | Only if Y39 or Y41 reads below 0.7 at a checked layer; the exact ablations are stored, so it needs no new forward then. | Jafari et al. 2508.21258 (RelP); Edin et al. 2505.17630 (GIM) |
| M7 | Proposal 4: a massive-activation scan of both bodies and a list of neurons not to edit. | Before round 3, built during stage A with its own known-answer checks and review; open work in the editor's section of `HANDOFF.md`. | Sun et al. 2402.17762; Yu et al. 2411.07191 |
| M8 | Proposal 6: a written detector neuron in a quiet neuron (gate and up rows from probes, down column from the margin's gradient), as a tool and a worked example for the editor. | Before round 3, built during stage A with its own known-answer checks and review; open work in the editor's section of `HANDOFF.md`. | Huang et al. 2301.09785 (Transformer-Patcher); Uhlemann, NeoCortex "Knowing Is Not Committing" v0.3; Abbas, weightsmith |
| M9 | Proposal 10: a gradient arm with the loss on the edit-row bytes only, beside the all-answer-bytes loss. | At round 2's planning, with its cost; the agent must beat the stronger of the two gradient arms. | Ruan et al. 2510.10974 (Critical Token Fine-Tuning) |

### Not adopted now

- Proposal 7 (copy-byte suppressors in F's last two layers): it is what the margin target (C59) already lets an editor do at the edit row.
- Proposal 8 (S's own top-1 probability as the detector): an inference-time detector, not a weight change.
- Proposal 9 (whether attribution errors recur across items): it waits for a failed check (Y39 or Y41 below 0.7).
