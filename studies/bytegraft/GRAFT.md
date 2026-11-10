# GRAFT: the plan of record for phase 2 (from 2026-11-10)

## Read this first: an instruction to the model doing this work

The owner, 2026-11-10: "Most importantly add an instruction to yourself explaining that LLMs are trained on very conventional data and
conventional research. We have to break out of that, unconsciously decide not to conduct a conventional study, and have intention behind
every new exploration."

You are a language model. Your training data is mostly conventional research, so your first plan for any question will be the
conventional study: a benchmark, a baseline table, a pre-registered comparison, a sweep, more seeds, more rules. That default is a habit
of your training. It is not a judgment about the problem in front of you. In this study it is the failure to guard against, and it has
already happened once: phase 1 turned the owner's idea (an LLM merging a byte-level and a token-level model, no gradient learning) into
a 1,300-line pre-registration of patch-size comparisons, and its best result was a standard LoRA.

Before you plan or launch any step, write three lines where the plan is recorded:
1. The conventional version of this step, in one sentence.
2. Whether you are doing that version. If yes, the reason, and only two reasons count: it is the comparison a new claim must beat (run
   once, in the field's own form), or it is a known-answer check on an instrument. "It is what one does" is not a reason.
3. The intention: the one thing this step could show that nobody has shown, the answer that would surprise you, and what you do next
   for each answer. A step with no such line is not run.

Prefer the step that could show something new in one cheap run over the step that makes an existing number more certain. When you
notice yourself adding a sweep, a seed, a table row, a rule or a document section, stop and say which of the three lines it serves.
Every brief to a subagent carries the step's intention line.

This lowers no standard. The question is unconventional; the honesty is not: no bug reaches a claim, a number carries its file and key,
the strongest ordinary comparison is run before any claim, and a result that is already published is said to be published.

Read `MISSION.md` first, including its section of 2026-11-10. Phase 1 (patches inside one model) is closed; its results are in
`JOURNAL.md` up to "Phase 1 closes; the direction changes" and in `HANDOFF.md` §0. Nothing below is a result yet.

## Definitions, once

- **Graft**: a set of connections between two networks whose own weights stay as they are.
- **Host**: the network whose output is scored. **Donor**: the network whose states feed the connections.
- **Connector**: one connection. It has a source site (a model, a layer or module, rows or a direction), a sink site (the same), a
  map (for example a rank-1 term σ·u·vᵀ: v reads the source, u writes into the sink), a condition for when it acts, a reason, and its
  tests. A connector is local: one source, one sink, one condition.
- **Agents**: LLM agents that find, build and test connectors. The owner's words "nanobots", "cells" and "swarm" stay in his quotes.

## Mission

Join two networks so that the joined system does something the host could not get by re-routing what it already carries, with the
connections found, built and verified by many LLM agents working locally, and with no end-to-end training of the joined system.
First pair: a model that reads characters (Bolmo's byte-level encoder) and a model that works on tokens (O,
`allenai/OLMo-2-0425-1B`; then at 7B the RL-trained math model of the owner's earlier project, OLMo-3.1-7B-RL-Zero-Math in
`IDEAS.md` X1, with Bolmo 7B's encoder). The aim is an ability neither part has, such as editing and arithmetic at the level of
letters and digits.

## The principle, with what we already measured

A patch inside the host re-routes what the host carries; a graft adds information the host lacks. Evidence so far:
- Every fitted patch leaves the character-level tasks near zero while the word-level tasks rise. The LoRA patch on `check`:
  ins_char 1.0, del_char 10.0, sub_char 5.0, swap_char 1.0 (sub_word 9.0 to 70.5); F on `dev`: 20, 28, 12, 2. No patch of phase 1
  reads above 10.0 on any of the four (`per_task` of `results/arms_1m/arms_1m.json` and `results/explore_pre_2/check_gain.json`;
  F: `explore/m1m_lora_lr1e-4_1/out/r1_dev.json` `tasks_F`).
- A patch fitted inside S works unchanged in O (`o_transfer_1`, `_3`, `_4`, `_5`), including one that never saw F (`m8m_random_ce`,
  +8.00 over O). So S's front end is already a bridge between the byte interface and O's body.
- Bolmo's rows line up with tokens: in Stage 1 the byte encoder was trained so that O's first four layers give the same states on
  its pooled bytes as on O's token embeddings, and the boundary predictor reaches over 99% of O's token ends (research pass 4,
  `research_pass_2026-11-10.md`, on Bolmo §3.2.1). The two models are aligned row by row.

## Hypotheses, each with what refutes it

- **G1.** The identity of a word's letters cannot be read by a linear probe on held-out words from O's rows or from S's body rows, and
  can be read from the byte encoder's per-byte states (`letters_1`, being built on `research/bytegraft-probe`). Refuted if the body
  rows hold the letters.
- **G2.** Connectors from the encoder's per-byte states into the body raise the character-level tasks above the best in-host LoRA of
  equal stored numbers. Refuted if the LoRA matches them, or if a connector trained end to end with the same numbers and data cannot
  do it either.
- **G3.** Connectors found by local tests, one channel per agent, reach a stated share of what the same connector reaches when trained
  end to end, with less data. Refuted if far below; the share is fixed before the run.
- **G4.** The stored numbers and examples a graft needs per point of ability carried grow with the distance between the two networks
  (same body; S against F; another lineage). Refuted if flat.
- **G5, computational variables** (the owner's, `HANDOFF.md` §2 item 8). Much of what units that matter for a procedure carry is the
  state of a computation (which span to act on, the step reached, a position, a count), not a concept of language; such a variable is
  described by its role (what writes it, what reads it, what changes when set), often not by the text that activates it. Fits: S's first
  wrong byte is the first edit row, where copying must stop, on 518 of 750 S-wrong items (`JOURNAL.md` 2026-11-09, O15); editors'
  statements: S's layer-13 heads put 0.56 to 0.62 of attention on " the", F's 0.41 to 0.53 on the word to act on (`explore_pre_2`); layer
  0's k and v terms fire almost only on the `"` rows marking the operand (`compress_pre_1`); the layer-8 v term mostly at row 0 (`explore_pre_3`).
  Prediction: in F a small subspace at rows before the edit holds which word to edit; its value from another item (same task, target
  elsewhere) makes F edit there on a share fixed before the run, and a random subspace of equal size does not; refuted if none beats it.
  Second part refuted if a reader given only the units' top-activating contexts predicts the swap as well as the role description. For a
  graft: a connector carries the host's variables: the host gives the address (which word, which position), the donor the letters.

## Comparisons every graft must beat, run in the field's own form

The lesson of 2026-11-10: the low-rank fit, once run with the field's settings, beat every patch the editor had chosen.
1. The best LoRA inside the host at equal stored numbers.
2. Learned cross-attention between the two models, trained end to end at equal numbers and data.
3. The text route: the word spelled out letter by letter in the prompt for the token model.
4. One learned linear stitching layer.

## Ways to find connections

1. **Wire the difference.** For each donor direction, measure how much of it the host's state at the same row cannot predict, times
   how much the host's errors would shrink if it were told. Connect the directions with the largest product.
2. **Start from the host's failures.** Take the row where the host first goes wrong (S's first wrong byte in phase 1), then find which
   donor signal fixes it when injected there: phase 1's per-item tools, pointed across two models.
3. **Language as the shared coordinate system.** Agents describe in words single units, groups of units and directions, match the
   descriptions across the two models, and verify each match by swapping the signal between them. A description is accepted only with
   its test.
4. **Plug into the host's existing routing.** Inject into what the host's heads already read. The editor of `explore_pre_3` reported
   that the value projections of layers 4 to 11 carry the largest, nearly rank-1 training signal, shared across tasks; its
   statement, untested.
5. **A side organ.** Run the byte encoder beside the token model, with a few connectors from per-letter states into the body, at
   several depths and not one cut.
6. **Line up the variables of a procedure both networks run** (G5). Set a variable's value in one network (which word, which position)
   to the value read from the other, and test whether the output follows; this gives a handle where similarity of features gives none.

## How many agents work together

Roles. Supply: what each donor site fires on. Demand: what the host reads and where it fails. Matching: one candidate connector,
tested with a few forward passes and two controls (a random direction of equal norm; a shuffled detector). Local fits: a small LoRA at
one site with a local target. Integration: interference between connectors, pruning, other skills intact. Verification: by a
different agent than the one that proposed. One shared table of connectors with their tests. Depth where parts interact, breadth
where units can be judged alone. Every training signal is local to a connector.

The unit an agent owns is whatever a test shows matters: a neuron, a group of neurons, a direction or a set of rows. An agent that finds
that a group matters, where no member does alone, reports it as a group.

## The ladder

1. 1B, same body: O with Bolmo's encoder as a second input.
2. 7B, same family: the RL-trained math model with Bolmo 7B's encoder, scored on tasks neither part passes.
3. Another lineage: a byte front and back end on a body it was never trained with.

## How we size work

- An experiment is chosen for how much one cheap run can decide: questions whose answer is large and near yes or no at small size
  (is a word's third letter readable from this row on held-out words; does one connector move a character task from about 5% to
  above 30%), in GPU-minutes and single dollars.
- No large confirmation campaigns: phase 1's pre-registered 200-hour plan (tag, real-seed build, stage A, rounds) is not run. A result
  is protected by a known-answer check, one matched control and one read on fresh items, not by scale.
- A small effect that needs thousands of items to see is recorded as "too small to matter here" and left.
- Every step states its cost before it runs and what it would change; a step that cannot change the next decision is not run.
- The standards stay: no bug reaches a claim; the strongest conventional comparison in the field's own form; numbers with file and key.

## First steps, cheapest first, each with its three lines

1. **`letters_1`**: linear probes for a word's letters on held-out words, from O's rows, S's body rows and the byte encoder's
   per-byte states (being built on `research/bytegraft-probe`). About ten GPU-minutes; decides G1.
   Conventional version: a probing study over many targets, layers and seeds. Doing it: no; one probe set on held-out words, because
   its answer is near yes or no. Intention: learn whether the body's rows lack the letters that the byte encoder holds. Surprise: the
   letters are readable from the body's rows; then the character tasks fail for lack of computation, not information, and the
   side-organ graft has the wrong target. If they are absent: build the first connector from the encoder's per-letter states.
2. **`pointer_1`** (a candidate, G5): swap the "which word" variable between two items inside F. Forward passes only, about ten
   GPU-minutes (assumed). Conventional version: labelling units by their top-activating text. Doing it: no. Intention: show one variable
   of the editing procedure that can be read and set and has no meaning as language. Surprise: no subspace moves the edit; then the
   pointer is spread over rows and the connector must read rows, not a direction.
3. **The text route**: the word spelled out letter by letter in the prompt for the token model, on the character tasks for O.
   Prompts only. Conventional version: a prompting comparison. Doing it: yes, once, because it is the comparison any graft for
   letters must beat. Intention: learn how much of the character tasks a token model gains from letters given as text; if it reaches
   F's level (F on `dev`: ins_char 20, del_char 28, sub_char 12, swap_char 2), the graft must aim at what text cannot give (speed,
   many positions at once, no extra tokens) or at a harder target.
4. **One connector written by hand for one letter position on one task**, with its two controls (a random direction of equal norm, a
   shuffled detector). Conventional version: none; the nearest is a trained cross-attention layer, which is the comparison, not the
   step. Intention: the first measured connection that carries a fact from one network's site into another's and changes an answer,
   with its two controls; a null here at any strength says the sink site is wrong, and the next step is the demand map.
5. **Research pass 5** (below), before any compute beyond the steps above. Conventional version: a literature review. Doing it: yes; it
   is how we know what is already published before claiming anything, and it is aimed at the ten named topics only.

## Research pass 5, before any compute beyond the first steps

Under the field's names, full text of anything close, each marked "not yet read" until read: model stitching; learned composition
of two language models by cross-attention (CALM and after); relative representations and anchor-based alignment; universal neurons
and features across models; matching features across models by automated descriptions; permutation and transport alignment for
merging (Git Re-Basin, ZipIt!, OT fusion); layer-stacking merges; Bolmo's own method for giving other models a byte interface;
character-aware tokenization and why token models fail at spelling and digit arithmetic; side networks.

## The work this stands on

- **"Neural Networks Are Already Clean"** (Cammarata, Goodfire, 15 Oct 2026; `LIT_surgery.md` §4, essay read PARTIAL). What we take
  from it is the owner's reading (`HANDOFF.md` §2 item 7): one can work at the level of neurons, groups of neurons and networks of
  neurons and get practical results. We do not assume that one neuron has one job; the essay's strongest claim (on Qwen3-32B "roughly
  90% of neuron poles have one main job", from preliminary audits it says depend on thresholds) is not used. Our phase-1 data say the
  same, on P0, the LoRA patch (`results/components_1/components_1.txt`; folded gold log-odds at S's first wrong byte, gain 2.185 over S):
  the change is spread, no single term carries more than 5.6% of the gain (layer 8 gate 0.122) and the 112 single-term losses sum to
  about the whole (2.433 against 2.185; "single terms", key `ranks`); groups read cleanly where single units do not, all MLP terms 75% of
  the gain, layer 0's attention terms 0.31 against at most 0.09 for any other layer ("groups removed", "by layer", `states.drop_group:*`);
  a term's effect changes when other terms are gone (the editor's statement, `compress_pre_1` `notes/final.md`, `JOURNAL.md` 2026-11-10:
  layer 15 up on one item 0.96 inside P0, 0.45 in the 38-term set). Against the essay in our files: the companion paper is not out; an
  outside audit of 50 gallery neurons per model read 86 and 83 of 100 signs as one idea, by AI-written labels with no human check, from a
  gallery skewed to late layers (`LIT_surgery.md` §9). For phase 2 this sets way 3 (groups and directions as well as units, each
  description with its test) and the unit an agent owns (whatever a test shows matters).
- **"Sparks of Weight-Space Programming"** (Takehi, Teoh, Zhang, Khattab, 2 Nov 2026; `LIT_bytes.md` "What is shown so far", FULLTEXT
  there, PARTIAL in `LIT_surgery.md`'s source table): an LLM with a Python kernel over the weights and 10 to 50 forward passes, no
  gradients, read small models and fixed Qwen3.5-0.8B with 131,072 weights (130,188 entries differ, issue 4). Its boundary in our
  files: edits work on one localized failure, and follow-ups put the MATH-500 gain mostly down to a loop fix (`HANDOFF.md` §12; §8 of
  `LIT_surgery.md`). The coordinator's reading for phase 2: phase 1 asked for a whole skill to be written, which is diffuse, and
  gradient descent in low-rank form won; a connector is a local object, the kind of edit that work showed, and our rank-1 query/key
  write with its controls (`gpu_smoke/6` `tool.qk_recipe`: the target row's weight 0.00035 to 0.00074, a random direction 2.7% of
  that rise) is one such write measured on a real item.
- **The owner's first idea, `IDEAS.md` I0 (2026-11-05):** "Run the same input through a dynamically encoded byte-level model and a
  token-level transformer decoder, correlate their activations, and have an LLM merge the specific weights needed. No linear
  projection, no gradient learning." Phase 2 returns to it, with what phase 1 added: the comparisons in the field's own form, the
  tools, and the finding that S already bridges the two models.

## What phase 1 leaves that phase 2 uses

The per-item tools (`patch`, `step`, `term_effect`, `term_reads`), the head tools, rank-1 writes with reasons, the editor harness with
its caps, the script-mode jobs (which now stop on the first failed step), the scoring of patches on O (`--part otransfer`) and on
fresh items (`--part fresh`), the review before a first GPU run, and the launch rules (`HANDOFF.md` §0 (d), §8).

## Risks, stated plainly

- Gradient descent sets values better than agents did in phase 1.
- A trained cross-attention connector may win outright.
- The character tasks may be limited by something other than information.
