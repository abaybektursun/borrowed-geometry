# GRAFT: the plan of record for phase 2 (from 2026-11-10)

Every step's full text as written before its launch, every correction tag and every removed paragraph is in git at `9a89295dc` (`git
show 9a89295dc:studies/bytegraft/GRAFT.md`).

## Read this first: an instruction to the model doing this work

The instruction is `MISSION.md`, section 'Read this first: an instruction to the model doing this work' (the owner's words of
2026-11-10 and the three lines written before any step is planned or launched).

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
First pair: Bolmo's byte-level encoder and a token model (O, `allenai/OLMo-2-0425-1B`; then at 7B the RL-trained math model of the
owner's earlier project, OLMo-3.1-7B-RL-Zero-Math in `IDEAS.md` X1, with Bolmo 7B's encoder). The aim is a margin over the host given
a LoRA fitted on the same data at equal stored numbers, on editing and arithmetic at the level of letters and digits; "an ability
neither part has" is too strong for editing: at 7B the token model trained on Bolmo's data reaches CUTE 72.9 against Bolmo's 78.6
(Bolmo Table 4). Digit arithmetic is the cleaner target (digit grouping alone takes 7 to 9 digit addition from 75.6 to 97.8, Singh and
Strouse 2402.14903). Nearest to "no end-to-end training": a closed-form ridge map of all KV layers within one family (2608.03893, 1.01
to 3.36B numbers), IGC (17M trained maps around a fixed calculator, 2501.00684), Bolmo's Stage 1, which is S (+1.3 CUTE). Ours: a few
located connections, found locally, across a byte/token interface.

## The principle, with what we already measured

A patch inside the host re-routes what the host carries; a graft adds information the host lacks. Evidence so far:
- Every fitted patch leaves the character-level tasks near zero while the word-level tasks rise. The LoRA patch on `check`: ins_char
  1.0, del_char 10.0, sub_char 5.0, swap_char 1.0 (sub_word 9.0 to 70.5); F on `dev`: 20, 28, 12, 2; no patch of phase 1 above 10.0 on
  any of the four (`per_task` of `results/arms_1m/arms_1m.json`, `results/explore_pre_2/check_gain.json`; F:
  `explore/m1m_lora_lr1e-4_1/out/r1_dev.json` `tasks_F`).
- A patch fitted inside S works unchanged in O (`o_transfer_1`, `_3`, `_4`, `_5`), including one that never saw F (`m8m_random_ce`,
  +8.00 over O). So S's front end is already a bridge between the byte interface and O's body.
- Bolmo's rows line up with tokens: Stage 1 trained the byte encoder so that O's first four layers give the same states on its pooled
  bytes as on O's embeddings, and boundaries reach over 99% of O's token ends (Bolmo §3.2.1). The two are aligned row by row.

## State of the evidence, 2026-11-12 (through `chain_2`, `diff_3` Run H, `diff_4`, `select_1`, `select_2` and `select_3`)

(0) Engineering stage, 2026-11-12; recounted from stored rows by AUDIT i (`JOURNAL.md`, the `wire` entries): attention weights
cross into the separately trained host with no map. Fifteen heads of H, each given one F head's attention weights over its own
values, take H from 12 to 76 of 160 test items and from 6 to 44 of 80 fresh items; S's weights on the same pairs give 10 and 8,
another item's weights 0 and 0. Adding the output-level part (`out` U, F's attention-output differences through the fitted map U)
gives 98 and 50. F alone reads 101 of 160 and 59 of 80 (`pair_1`'s F rows): the joined system is level with F alone on the test
items and below it on the fresh items (−0.1125, −0.2125 to −0.0125; AUDIT i). On `main` the donor's weights alone give 77 of 160
(`route_1`). The pairs were found by a greedy search on a whole-answer score over 80 labelled dev items; nothing fixed the
length 15. Given the search's 15 host heads, or its eight F heads, the published attention-map match picks partners worth 17 to
27 of 120 select items; applied to every host head it gives 0; the search's pairs 57 (pairs alone, counts only). Still owed: the
published output-level method in its byte-level form. On a host of another model family, Pythia 1.4B (GPT-NeoX, its own
tokenizer; step 32; AUDIT j): the first 15 pairs of the same kind of search, fixed by rule before the read, take Pythia from 10
to 70 of 160 test items and from 3 to 35 of 80 fresh items; S's weights give 8 and 4, another item's weights 0 and 0. This is
re-routing of the host's own content along the donor's attention weights; on both hosts F alone is above the joined system.

(1) Holds: on shared coordinates the internal join brings the token model to the donor's level, about two thirds of its gain through
the host's own MLP blocks.
(m) `diff_3` Run M, on `main`, the four edit tasks (160 items): the replace-form join at the deciding rows reads 0.594 (`main` alone
0.100), a direct write of the same landed changes to the final norm's input 0.263; join − control +0.331 (0.250 to 0.4125), share
0.329 (0.182 to 0.468; printed 0.171 to 0.481 from the bootstrap whose two tasks share draws, AUDIT h2). At carried rows every head's
output is F's, so the part through the body is `main`'s MLP blocks; the writes at
layers 0 to 11 have no direct effect (−0.006) and carry +0.156 (0.0875 to 0.225) (`results/bytegraft/join/diff_3m/out/metrics.json`
`steps.results.diff3.differences`). The join is not above the donor: F alone 0.631 (`join_3`
`steps.results.scoring.strict.accuracy.word.F`), join − F −0.0375 (−0.106 to +0.031). `P2`, a token-readout form of proxy tuning,
reads 0.256; the published byte-level form was not run, so no sentence says a join is above proxy tuning.
(a) F's attention outputs written into O at matched rows at every decoding step, with no training: 12 tasks 0.227 to 0.456, word tasks
0.175 to 0.630 (`join_3`). S's write scaled to F's landed size at the deciding rows reads 0.195 (+0.020, −0.035 to +0.075) where F's
reads 0.625 (`results/bytegraft/join/srows_1/out/metrics.json` `steps.summary`); F's writes from another item 0.031, the text
following that item on 397 of 480 (`results/join_3/other_follows.json`).
(b) The deciding rows, about 3% of the rows, carry 0.93 to 0.99 of the gain (`join_4`). (c) Where the parents differ on factual
questions the joined answer is O's on 82 items and F's on 33 (`results/pair_1/readouts.json`). (d) A rank-1 LoRA trained on O lands
where the untrained join lands: 0.444 against 0.390 over the 12 tasks (`olora_2`).
(n) Connections chosen by agents given the evidence table and 60 scored sets (`select_1`): their sets read 0.394 and 0.363 on the 160
test edit items, level with the gradient ranking (0.356; +0.022, −0.031 to +0.078, so +0.08 or −0.03 is not excluded) and above random
search and a ridge-surrogate sampler, which had no table (0.144; +0.234, 0.175 to 0.294) (`results/select_1/combined_metrics.json`
`steps.results.select.strict`). A scripted search with the same table and the same number of scored sets matches the agents on both
item sets (`select_2`: A − S +0.003, −0.059 to +0.066, on the 160 test items; −0.031, −0.125 to +0.0625, on 80 fresh edit items;
`results/bytegraft/select/select_2_final/out/metrics.json` `steps.results.select2.strict`): no part of the advantage is shown to come
from the language model (the agents up to 0.066 above on the test items and 0.056 above on the fresh items are not excluded; AUDIT g
§3). The script was designed with hindsight of the agents' work (its best first-round set is agent_b's), which favours it on both item
sets. The tie was not a ceiling for 16 heads: greedy forward selection with 1,048 scored sets reads 75 of 160 and 38 of 80, above the
agents' mean by +0.091 (0.034 to 0.147) and +0.131 (0.050 to 0.2125) (`select_3`;
`results/bytegraft/select/select_3_final/out/metrics.json` `steps.results.select3.strict`). The agents and the table-holding script
(60 scored sets each) and the gradient ranking (no scored sets) are together. Greedy, with 1,048 scored sets and a pool that holds the
agents' and scripts' heads, is above all three on the 160 test items. On the 80 fresh items it is above the agents' mean, while its
intervals against the table script and the gradient set reach 0. The agents are narrowly above a script without the attention-change
rankings, and a script with them matches the agents. No accuracy of the language model beyond the table is shown. What the agents did
show: in 60 scored sets they reached fit scores (agent_b 1.798, agent_a 1.960) that greedy passes after 685 and 810 scored sets.
Greedy's pool holds nine heads from the agents' and scripts' sets, and its prefixes at those steps contain one of them, (13, 9); at
step 9 the next candidate, (12, 1), scored 0.0007 less. Both agents chose (13, 9), which is useless alone by fit score (193rd of 256)
but 7th of 256 in the table's operand attention-change column; `script_columns` had it among its 54 candidates and did not keep it. A
script with the same table reaches agent_b's 1.80 in 60 sets, not agent_a's 1.96 (best 1.804). On unseen items agent_a's lead over
that script is 3 of 160 and 1 of 80, inside the intervals. The fit-score point is about the table and is not shown to be about the
language model. Overfitting to the fit items is not excluded on the fresh items (AUDIT h §3). Two agents, one task, one run each.

(2) Published: the output-level part, proxy tuning (2401.08565; across tokenizers through a byte interface, 2506.14123 §4.4), all that
crosses into separately trained networks so far.
(j) `diff_1`, host H (stage 1's end): the frozen rule prints "not readable" (its reference on `main` read −0.025 strict). Exploratory:
F's difference from S added after H's norm at the deciding rows through `U`, the map built from the two unembedding matrices, raises
the edit tasks from 0.075 to 0.281 (+0.206, 0.150 to 0.263; one of five maps); `Upts` (Emb2Emb) and `wdiff` (2503.20110) give 0.000
(`results/bytegraft/join/diff_1/out/metrics.json` `steps.results.diff.differences`).
(k) `diff_2`: on 80 fresh edit items 0.075 to 0.263 (+0.1875, 0.100 to 0.275), − other item +0.175 (0.100 to 0.2625 with independent
task draws; printed 0.0875; AUDIT h2). The same
vectors written once to the final norm's input (P1H) read 0.294 (`dF_U` − P1H −0.0125, −0.075 to +0.050; share 1.06, 0.76 to 1.46):
the body adds no accuracy that is shown; `P2` 0.269 (`results/bytegraft/join/diff_2a/out/metrics.json` `steps.results.diff2`). It
reaches the 50% and 10% checkpoints (+0.225, 0.169 to 0.281; +0.175, 0.119 to 0.231; `diff_2b` `steps.results.diff2.hosts`).

(3) Open: the internal part across coordinates, the character edits; and what does not hold.
(l) An internal join into a separately trained network: not shown. `diff_3` Run H at H, exploratory: `dF_proc` 0.225 against its
direct write's 0.325; a residual rotation at layer 11 raises H from 0.075 to 0.194 (+0.119, 0.069 to 0.169), +0.0875 (0.0375 to
0.1375) beyond its direct write, not shown to follow the item (+0.050, −0.025 to +0.125 with independent task draws, printed +0.1375;
80 items; AUDIT h2); one arm of five
(`results/bytegraft/join/diff_3h/out/metrics.json` `steps.results.diff3.differences`). On 80 fresh edit items it does not hold (H
alone 6, the arm 10; +0.050, −0.0125 to +0.1125 (the job printed 0.000 to +0.1125 from a bootstrap that resamples two tasks at the
same positions; AUDIT h2); `results/bytegraft/join/diff_4/out/metrics.json` `steps.results.diff4.differences`),
and the join line is closed.
(g) Character edits: every strict read, for every model and join, is at or below 0.25. They do not compose at 1B: spelling, editing
the letters and rebuilding the word read 0.050 (F) and 0.006 (O), below the direct route in F (−0.094, −0.150 to −0.0375 (printed
−0.1625 from the bootstrap whose ins_char and sub_char draws coincide; AUDIT h2);
`results/bytegraft/chain/chain_2/out/metrics.json` `steps.results.chain`).
(i) No-map joins with stage 1's end, 50% and 10% as host read 0.000 on the word tasks, the hosts alone 0.170, 0.140, 0.115
(`results/bytegraft/join/dist_1/out/metrics.json` `steps.summary.dist`). By its weights H is a separately trained network: 112
weight-matrix cosines within ±0.002 of `main`'s (`diff_1` `steps.results.diff.host_facts.tensors`). `map_1` is not a test of a linear
map: `main`'s own writes through its maps change 194 of 200 texts (`results/map_1/recompute.json`
`texts.differ_from_H_alone.main_map`).
(e) No arrangement tried is above F alone on CUTE plus questions (two-set mean 0.389 against F's 0.460; `pair_1`). (f) "Contains this
letter" only in the join: 18 of 19 against O's 9 on words of 1 to 3 letters (`join_3`), uncertain on longer words. (h) The match
connection is a probe's answer written by the host (`AUDIT_2026-11-11.md` §8.12).
Against the plan's premise at this size: information a host lacks can be handed over as text (the word letter by letter gives O 25 of
25 on spelling, which is copying the gold), and the donor alone is above the join (F 0.510 against 0.456 over the 12 tasks, `join_3`).

## Hypotheses, each with what refutes it

- **G1.** A word's middle letters (positions 3 to n−2, words of 6 or more letters) are not readable from O's rows or S's body rows
  at any layer as well as from the byte encoder's per-byte states, on lemma-disjoint held-out words (`letters_1`). Presence and first
  letter are known to be readable from token rows (Kaushal and Mahowald 2206.02608; Hiraoka and Okazaki 2402.09808: the N-th letter at
  51.4% by an MLP). Refuted if the middle letters read as well from the body as from the encoder.
  Outcome (`letters_1`; `results/bytegraft/probe/letters_1/out/metrics.json` `best`): not refuted; middle letters read 0.948 (S) and
  0.976 (F) at their own byte and 0.15 to 0.17 from the last row of S, F and O (most frequent letter 0.12); one carrier, one seed.
- **G2.** Connectors from the encoder's per-byte states into the body raise the character-level tasks above the best in-host LoRA of
  equal stored numbers. Refuted if the LoRA matches them, or if a connector trained end to end with the same numbers and data cannot
  do it either.
  Outcome so far ("State of the evidence", (d), (g)): not shown; `connector_2` (first steps, 7) was not run, no strict read of the
  character edits is above 0.25, and the LoRA trained on O lands where the join lands.
- **G3.** Connectors found by local tests, one channel per agent, reach a stated share of what the same connector reaches when trained
  end to end, with less data. Refuted if far below; the share is fixed before the run.
  Outcome so far: not tested as stated; agents' head choices match a fixed script with the same table ("State of the evidence", (n)).
- **G4.** The stored numbers and examples a graft needs per point of ability carried grow with the distance between the two networks
  (same body; S against F; another lineage). Refuted if flat.
  Outcome so far: not measured. The earlier public checkpoints tried as hosts are separately trained networks by their weights, not
  points at known distances; the no-map join carries only on `main`, and into them only an output-level part is shown ("State of the
  evidence", (i) to (l)).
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
  Outcome so far for a graft (2026-11-11; "State of the evidence", (a) to (c)): in the join the host does not give the address; which
  word, which edit and which answer come with the donor's attention writes (`join_3`, `join_4`); the factual answer stays with the host.
- **G6, local regimes** (the owner's, `HANDOFF.md` §2 item 9). Each known description is right somewhere and wrong elsewhere: a linear
  direction; a curved low-dimensional set; sparse features sharing few dimensions; one unit, one job; a table of memorized cases; a
  procedure's state. A site (a subspace at a layer, over inputs) is in one regime, told by cheap tests before it is described or
  changed. Linear: effect proportional to size, changes add, a rescaled random sample keeps it. Curved: fewer dimensions along the set
  than a linear fit needs; the straight midpoint of two values breaks the behaviour, a real intermediate does not. Memorized: the
  effect sits on few items, not on held-out ones. One unit: one neuron carries most of the direction. Procedure state: a swap between
  two inputs moves the behaviour as predicted (`pointer_1`). Read so far: F − S fails the linear tests on S (half gives 7.67 of 30.50
  points; the attention and MLP halves interact, +1.13 of 3.00 log-odds; `JOURNAL.md` 2026-11-10, "the body split on log-odds"); P0 is
  additive (single-term losses 2.433, gain 2.185); F spells words just outside its training list as well as inside (68.0, 68.0,
  `SPEC.md` §2.0): one behaviour, two regimes. Caution: accuracy is a threshold; dose reads are not on log-odds. Predictions: (a) no
  one regime covers a task's sites (refuted if one description covers nearly all the effect at every site); (b) the diagnosed regime
  predicts which change works (rank-1 where linear, a swap at a procedure's state, a per-case edit where memorized; refuted if success
  ignores it; phase 1's whole neurons were the wrong unit for an additive rank-1 change); (c) a constrained refit moves computation
  into an easier regime, checked by a swap or transfer (P0 against F − S). Graft: a connector's form matches the regime at source and
  sink; `pointer_1`, `swap_1` check that two local descriptions agree where they overlap. Unchecked: per-site regime diagnosis
  (2301.04709 abstract only; non-linear features, manifolds).

## Comparisons every graft must beat, run in the field's own form

The lesson of 2026-11-10: the low-rank fit, once run with the field's settings, beat every patch the editor had chosen.
1. The best LoRA inside the host at equal stored numbers, fitted on the same data (for O: D_c tokens).
2. CALM (Bansal et al. 2401.02412) in its own form: linear projections and cross-attention from every 4th donor layer into evenly
   spaced host layers, both models frozen, trained end to end at equal numbers and data.
3. The text route: the word spelled out letter by letter in the prompt for the token model.
4. One learned linear stitching layer.
2 and 3 are run when a connector exists, not before. Every connector test carries, beside its random direction of equal norm and its
shuffled detector: a mismatched item's donor states, the host feeding itself, host-only training with the same numbers (KV-relay audit
2608.04893; PLatour 2611.06976), and CALM's random donor, an untrained encoder of the same shape.

## Ways to find connections

1. **Wire the difference.** For each donor direction, measure how much of it the host's state at the same row cannot predict, times
   how much the host's errors would shrink if it were told. Connect the directions with the largest product. First read, before any
   connector: the Information Imbalance asymmetry, Δ(donor → host) against Δ(host → donor), per layer pair (2505.17101).
2. **Start from the host's failures.** Take the row where the host first goes wrong (S's first wrong byte in phase 1), then find which
   donor signal fixes it when injected there: phase 1's per-item tools, pointed across two models.
3. **Language as the shared coordinate system.** Agents describe single units, groups of units and directions in words, match the
   descriptions across the two models, and verify each match by swapping the signal; a description is accepted only with its test.
4. **Plug into the host's existing routing.** Inject into what the host's heads already read; the editor of `explore_pre_3` reported
   that layers 4 to 11's value projections carry the largest, nearly rank-1 training signal, shared across tasks (untested).
5. **A side organ.** Run the byte encoder beside the token model, with a few connectors from per-letter states into the body, at
   several depths and not one cut. Published as CALM, trained end to end; new here: connectors found by local tests, few of them, byte
   to token, on character tasks.
6. **Line up the variables of a procedure both networks run** (G5). Set a variable's value in one network (which word, which position)
   to the value read from the other, and test whether the output follows; this gives a handle where similarity of features gives none.
   Published as Model Alignment Search (Grant 2501.06164) on small networks and fine-tunes of one 1.5B base; not shown between
   pretrained models of different families or interfaces.
7. **Match readers by weights** (added 2026-11-10 from Tigges et al., `LIT_surgery.md` §4a). Inside one model a neuron's output column
   lines up with the gate rows of a few specific later neurons (|cos| above 0.3) and a random direction's does not; this uses no data.
   In our lineage a neuron keeps its index (S's body is O's by hash; F was trained from it), so the host neurons that would read a
   donor neuron can be listed from the two weight files alone. Published within one model; not shown between two.
8. **Count what must cross, in neuron events** (same source; step 5). A neuron event is one neuron's write at one row and layer. With
   the donor running beside the host, give the host only the M events where the two differ most and read how much of the donor's
   advantage arrives. A small M means each crossing can be named, described and tested by one agent; a large M means the crossing
   unit is a direction across many neurons, which is what phase 1's rank-1 LoRA writes.

## How many agents work together

Roles. Supply: what each donor site fires on. Demand: what the host reads and where it fails. Matching: one candidate connector,
tested with a few forward passes and the controls listed under the comparisons. Local fits: a small LoRA at
one site with a local target. Integration: interference between connectors, pruning, other skills intact. Verification: by a
different agent than the one that proposed. One shared table of connectors with their tests. Depth where parts interact, breadth
where units can be judged alone. Every training signal is local to a connector.

The unit an agent owns is whatever a test shows matters: a neuron, a group of neurons, a direction or a set of rows. An agent that finds
that a group matters, where no member does alone, reports it as a group.

## The ladder

1. 1B, same body: O with Bolmo's encoder as a second input.
2. 7B, same family: the RL-trained math model with Bolmo 7B's encoder, scored on tasks neither part passes.
   Not feasible on one L40S under the fp32 rule (`FEASIBILITY_pair2_2026-11-11.md` §3).
3. Another lineage: a byte front and back end on a body it was never trained with.
   The public stage-1 checkpoint tried as host is another body: its weight matrices are uncorrelated with `main`'s, and no linear
   map relates their embeddings (`diff_1`) [corrected 2026-11-11, AUDIT d §8.4].

## How we work (the owner's order of 2026-11-12; `HANDOFF.md` §2, 14 to 18)

"There is scientific rigor and there is effectiveness. We only care about effectiveness. Except in the cases where scientific
rigor is more effective." (the owner, 18)

Short on purpose. A rule that code can enforce is in the code, not here; the earlier text of this section is in git.

Three stages, in order. (1) Engineer aggressively until there is a positive signal. (2) More engineering and exploration around
that signal. (3) Only then studies. A study is run earlier only when its answer gives large leverage on what to build.

**Where we are (2026-11-12, 16:15Z): stage 2.** Stage 1's target was the separately trained host H doing the donor's word
edits with no training of the joined system, read as strict edit accuracy on H (H alone 0.075; best output-only wiring 0.325);
a positive signal was a wiring clearly above the best output-only wiring on unseen items. That signal is in: 15 `weights`
pairs take H from 12 to 76 of 160 test items (the best output-only wiring 52), and Pythia 1.4B, another model family, from 10
to 70 (state (0); step 32).

**What we are building now.** The joined system at the donor's own level on both hosts, then on a second model family and
for a second skill. Scoreboard: strict right count on the 160 test items, per host; the bar on each host is F alone, 101.

**The build loop (the default).**
- A candidate join is data: a wiring spec sent to the `wire` service, scored in about a second. No plan entry, review, journal
  entry or audit per candidate. The board holds every scored spec.
- A plan entry, with the three lines, is written per build (a new part, a new service), not per candidate.
- Each new piece of code has a known answer that ties it to a stored result, with an input that makes it fail, and one narrow
  review before its first GPU use. A bug gives a false number; nothing else is checked at this stage.
- Counts on the scoreboard decide what to try next. Large differences only; no intervals, no sentences frozen in advance.
- Use everything that works, published or not, and say what is published.
- The process is part of the product: after each session, the slowest step of the loop is measured and removed in code
  (`meta/META.md`, `meta/FAILURES.md`).

**When a signal appears.** Before it is called a result: one read on fresh items, the strongest conventional method in its
published form beside it, and an independent reader of the artifacts.

**A study (the exception).** A frozen rule, a matched control, a fresh read, an audit, and a literature pass that returns the
close papers' experiments. No replications.

## First steps, cheapest first, each with its three lines

1. **`pointer_1`** (G5), 2026-11-10. Asked: where F holds which word to edit, and whether its value can be swapped between items.
   Outcome: by the middle of the body a state at each candidate word's own row (clearing it stops the edit, 8 of 8 in S + P0 and O +
   P0); at the operand's rows no subspace of up to 32 directions moves it. `JOURNAL.md` 2026-11-10, "`pointer_1` (G5)".
2. **`swap_1`**, 2026-11-10. Asked: whether the same variable swaps between models (S and O, F into S + P0, F into O). Outcome: run
   inside `pointer_1` with no map; the swap works at the host's own rates from F into S + P0 and into O + P0; S + P0 into F had 8
   pairs, too few. `JOURNAL.md` 2026-11-10, "`pointer_1` (G5)".
3. **`letters_1`** (G1), 2026-11-10. Asked: whether a word's middle letters read from the body's rows as well as from the byte
   encoder's per-byte states. Outcome: exit 1 at the own-byte control, every result saved; middle letters read at their own byte, and
   near the most-frequent-letter level after pooling, in S, F and O. `JOURNAL.md` 2026-11-10, "`letters_1` (G1)".
4. **One connector found by local tests**, 2026-11-10, run as `rand_1` and `connector_1`. Asked: does a letter read from the encoder's
   per-byte state, written as one direction at the deciding row, change an answer. Outcome: S + P0's spelling of 25 held-out words 6
   to 14 free running (no random direction decoded); F has no room. `JOURNAL.md` 2026-11-10, "`rand_1`", "`connector_1`".
5. **`tails_1`** (ways 7 and 8), 2026-11-10, run as `tails_2`. Asked: how many neuron events must cross from F into S for S to gain
   F's advantage. Outcome: no count exists; F's MLP writes give −0.04 of its advantage, its attention outputs alone 0.81, so the unit
   is the attention write. `JOURNAL.md` 2026-11-10, "`tails_1` and `tails_2`".
6. **`pointer_2`** (G5), 2026-11-10. Asked: does one direction, the per-word state, make a model edit the word at whichever row it is
   added. Outcome: in F it moves a deletion to a third word on 7 of 12 test pairs, as full rows do (6 of 12), controls 0 (del_word
   only; frozen pooled reading "ceiling below the line"). `JOURNAL.md` 2026-11-10, "`pointer_2`".
7. **`connector_2`**, 2026-11-10. Asked: the letter connector where the ability is missing (the next letter written while F copies a
   word under del_char). Outcome: not run; no journal entry.
8. **`bench_1`, the instrument server**, 2026-11-10. Asked: one warm instance serving reviewed operations, so that a question takes
   about 10 minutes, not 90. Outcome: built; it reproduces stored results exactly and served the bench questions (`bench_1` to
   `bench_3`). `JOURNAL.md` 2026-11-10 to 11, "`bench_1` and its first four questions".
9. **`connector_O`**, 2026-11-10. Asked: the letter connector with the token model O as host and S's encoder beside it (O's body
   tensors equal S's). Outcome: works on O and O + P0 (real words 11 → 15 and 6 → 14 of 25); the byte model's directions work
   unchanged (0.87 to 0.99 of the host's own; expected). `JOURNAL.md` 2026-11-10, "`connector_O`".
10. **`heads_1`**, 2026-11-10. Asked: the smallest fixed set of F's attention heads whose writes give S, and O, most of F's advantage.
    Outcome: all heads make O pick the gold token on 0.88 of 48 items it had wrong (LoRA patch 0.65, no-skill donor 0.00; items chosen
    because F answers them); spread (top 16 heads 0.44 to 0.48). `JOURNAL.md` 2026-11-10, "`heads_1`".
11. **`join_1`**, 2026-11-11. Asked: O joined to F's attention writes at every decoding step, answering whole items. Outcome: on 340
    dev items over the 12 tasks O 0.192, joined to F 0.390, joined to the no-skill donor 0.167, F alone 0.492. `JOURNAL.md`
    2026-11-11, "`join_1`".
12. **Next after `join_1`**, 2026-11-11. Asked: the join on fresh items (a), a LoRA on O (b), what the writes do not carry (c), the
    join plus the match connection (d). Outcome: (a), (d) ran as `join_2`: 0.485 on 600 published items (0.472 strict), assembled
    0.500, no interference; (b), (c): step 13. `JOURNAL.md` 2026-11-11, "`join_2`".
13. **After `join_2`**, 2026-11-11. Asked: is the contains_char answer in F's body (a), do F's early rows close the letter gap (b),
    the LoRA against the join (c). Outcome: (a) at point 13 taken together (0.76, test half, no no-skill control), not in the last
    row; (b) no; (c) 0.444 against 0.390. `JOURNAL.md` 2026-11-11, "bench questions 6 and 7 (`bench_2`)", "`olora_1` and `olora_2`".
14. **An independent read**, 2026-11-11. Asked: a different model recomputes the headline numbers from the stored rows. Outcome: every
    headline number recomputes equal; 13 of 14 claims hold with a correction, 1 does not (`AUDIT_2026-11-11.md`; audits b to e
    followed). `JOURNAL.md` 2026-11-11, "the independent audit".
15. **`join_3`**, 2026-11-11. Asked: the join under strict scoring, with a size-matched no-skill donor and F's writes from another
    item. Outcome: 12 tasks 0.227 to 0.456; the no-skill donor 0.190 (not matched at the deciding rows); another item's writes 0.031,
    the text following it on 397 of 480. `JOURNAL.md` 2026-11-11, "`join_3`".
16. **`join_4`**, 2026-11-11. Asked: is the gain carried at the context rows or at the deciding rows, and at which layers. Outcome:
    the deciding rows alone give 0.93 of it (word tasks 0.99), the context rows 0.15; the last four layers 0.66 ("need both layer
    ranges") and 0.71 ("the last four layers suffice"), intervals across the 2/3 line. `JOURNAL.md` 2026-11-11, "`join_4`".
17. **`pair_1`**, 2026-11-11. Asked: both parents and the join on sets where each parent leads (Jeopardy, CUTE). Outcome: questions O
    0.4575, F 0.3825, joined 0.4275; CUTE O 0.183, joined 0.350, F 0.5375; two-set mean 0.389 against F's 0.460: not above both
    parents. `JOURNAL.md` 2026-11-11, "`pair_1`".
18. **`q_token_rows`**, 2026-11-11, a bench question (`bench_3`). Asked: F with O's residual rows at the prompt rows at point 3: do
    F's questions rise and CUTE stay. Outcome: questions 0.390 against 0.400 (−0.010, −0.043 to 0.023); CUTE 0.5375 to 0.333; printed
    "CUTE falls" only. `JOURNAL.md` 2026-11-11, "bench question `q_token_rows` (`bench_3`)".
19. **`dist_1`**, 2026-11-11. Asked: the same no-map join with earlier public checkpoints of the token model as host. Outcome: on
    `main` it reproduces `join_3`; with stage 1's end, 50% and 10% both joins read 0.000, the hosts alone 0.170, 0.140, 0.115.
    `srows_1` ran beside it. `JOURNAL.md` 2026-11-11, "`dist_1`", "`srows_1`".
20. **`map_1`**, 2026-11-11. Asked: F's skill carried into stage 1's end through closed-form per-layer linear maps of the attention
    outputs, replace form. Outcome: printed "not readable"; F 0.000 and 0.045; `main`'s own writes 0.105 against the host's 0.170: the
    maps fail their identity pair, so not a test. `JOURNAL.md` 2026-11-11, "`map_1`".
21. **`diff_1`**, 2026-11-11. Asked: only F's difference from S, added to H's own writes at the deciding rows through five maps,
    beside `wdiff` (on `main`, phase 1's `o_transfer_1`). Outcome: frozen rule "not readable" (R −0.025 strict); exploratory, `U`
    raises H from 0.075 to 0.281 (+0.206); `Upts` and `wdiff` 0.000. `JOURNAL.md` 2026-11-11, "`diff_1`".
22. **`diff_2`**, 2026-11-11. Asked: does `diff_1`'s gain hold on fresh items, is it inside the host, how far does it reach. Outcome:
    "holds" (+0.1875 on 80 fresh items); "a direct write to the final norm accounts for it" (P1H 0.294 against 0.281); "reaches" the
    50% and 10% hosts. `JOURNAL.md` 2026-11-11, "`diff_2`".
23. **`diff_3` Run M**, 2026-11-11. Asked: on `main`, the join against a direct write of the same landed changes, and against `P2`.
    Outcome: 0.594 against 0.263, +0.331 (0.250 to 0.4125), printed "the body takes part; share 0.329 (0.171 to 0.481)" (0.182 to
    0.468 with independent task draws, AUDIT h2); `P2` 0.256.
    `JOURNAL.md` 2026-11-11, "`diff_3` Run M".
24. **`diff_3` Run H**, 2026-11-11. Asked: do closed-form rotations at H carry the internal part, each against its direct write.
    Outcome: `dF_proc` 0.225 against 0.325; layers 5 and 8 "does not"; layer 11 0.194, +0.0875 over its control, "carries; the body
    takes part; does not follow the item". `JOURNAL.md` 2026-11-11, "`diff_3` Run H".
25. **`chain_1`**, 2026-11-11, run as `chain_2`. Asked: do F and O perform the four character edits when spelling, word editing and
    rebuilding are chained through text. Outcome: 0.050 (F), 0.006 (O); F chain − direct −0.094 (−0.1625 to −0.0375) (−0.150 to
    −0.0375 with independent task draws, AUDIT h2): "the chain is
    not above the direct route". `JOURNAL.md` 2026-11-11, "`chain_1` and `chain_2`".
26. **`diff_4`** (added 2026-11-11 after `diff_3` Run H; written before its launch). The fresh read that step 23 froze for a rotation
   printing "the body takes part" at H.
   Part of the mission's sentence tested: a host using a donor's signal in its own layers, across separately trained networks, with no
   training. Conventional version: none beyond the rotation itself (published forms: Ariadne 2610.32581, RISE). Fourth line:
   2606.03280 reports no effect from additive injection through a linear translator (cosine 0.97) between two Pythia sizes; RISE
   reports gains of at most about 3.4 points with no direct-write control; neither has a fine-tune's difference or an other-item
   control. This run adds only the confirmation of one arm.
   What runs: at H, the layer-11 residual rotation of the donors' difference, its direct-write control and its other-item control, on
   `pair_1`'s 80 fresh edit items, and the other-item control on all 160 original items.
   Intention: whether the one positive arm of Run H survives fresh items and follows the item. Surprise: it does both. Then: a
   closed-form rotation at one late-middle layer carries part of the internal join into a separately trained network; the layer sweep
   (10, 12, 13) and the size of the effect against the direct write are next, and agents are not needed for this target. If it fails
   either: the join line is closed as planned and nothing more is run on it.
   Rule (frozen before launch; edit tasks, strict, lenient beside, paired intervals): "holds on fresh items" when (`dR_11` − H alone)
   on the 80 fresh items has its interval above 0 and its mean is at least 0.059, "does not hold" when the interval holds 0 or lies
   below 0, else "partly"; "the body takes part on fresh items" when (`dR_11` − `PR_11`) on the fresh items has its interval above 0;
   "follows the item" when (`dR_11` − `dR_11_other`) over the 240 edit items of both sets has its interval above 0. "The internal part
   crosses at layer 11" only when all three are positive. Known answers: the rotation's held-out error equals Run H's; `dR_11`
   re-decoded on 20 items reproduces Run H's rows; H alone reproduces the stored rows. Cost: about 20 GPU-minutes.
   Reading of the item sentence, fixed before the numbers (pre-launch review `review_2026-11-11_diff4.md`, C1): the pooled 240 items
   include the 160 on which this arm was picked as Run H's one positive, so the pooled sentence leans toward "follows". The difference
   `dR_11` − `dR_11_other` on the 80 fresh edit items alone is computed from the stored rows and is the one that counts for "follows
   the item".
   Run 2026-11-11 (`JOURNAL.md`, "`diff_4`"; `results/bytegraft/join/diff_4/out/metrics.json`): printed "does not hold; the body takes
   part on fresh items; follows the item"; on the 80 fresh items H alone 6, `dR_11` 10 (+0.050, 0.000 to +0.1125; −0.0125 to +0.1125
   with independent task draws, the sentence "does not hold" in 50 of 50 seeds, AUDIT h2), `dR_11` −
   `dR_11_other` +0.0625 (0.000 to +0.125). The join line closes.

27. **`select_1`** (added 2026-11-11 after the three lines closed; written before its launch). Agents choosing where to connect,
    against black-box search at equal evaluations and against the gradient ranking.
    Part of the mission's sentence tested: "connections found ... by LLM agents working locally". It is the first test of that
    part in phase 2.
    Conventional version: rank the heads by a gradient attribution and carry the top ones (`heads_1`), or search the subsets
    with a black-box optimizer. Doing it: both, in the same job, as the comparisons.
    Fourth line, the closest published experiments (research pass 9, C): MAIA Table 2 (an agent's choice of 22 units reads 0.837
    against 0.757 for an L1 choice and 0.705 for random, on an image classifier, followed by a refit); 2603.24647 Table 3
    (hyperparameter search: CMA-ES 0.9785 and TPE 0.9768 are ahead of pure LLM agents, a hybrid is ahead of both). Ours,
    `heads_1`: the top 16 heads by gradient order give 0.44 to 0.48 of the gain. This run differs: choosing attention heads for a
    join of two language models, agents against black-box search at an equal number of evaluations. Not in any table found.
    What runs: on `main` with F as donor, a connection set is at most 16 of the 256 attention heads, carried at the deciding
    rows. One scorer serves every method: a set's mean gain in gold log-odds on a fit set of dev edit items, teacher-forced.
    Each method gets 60 scored sets. Two agents (Opus, independent) get an evidence table per head (where each head attends,
    how far F's write differs from `main`'s, its direct effect on the gold token) and propose 20 sets a round for three rounds.
    Comparisons: random sets; a black-box search with a linear surrogate over head membership (three rounds of 20); the top 16
    by gradient attribution and by direct effect (no scored sets); as references, all 256 heads, none, and a screen of every
    single head (256 scored sets). Every final set is then decoded free-running on the 160 published edit items, which no
    method sees.
    Intention: whether agents reading interpretability evidence choose connection sites better than search without it.
    Surprise: both agents are above black-box search and level with the gradient ranking. Then the form to build on is agents
    choosing and a fit setting values, on a target where no gradient is available. If black-box search is level with or above
    the agents: the agent claim has failed in its most favourable form, and the study ends with a short write-up.
    Rule (frozen before launch; the 160 test items, strict, paired intervals): A is the mean of the two agents' final sets; BB
    is the better of the two search methods by its fit score. "Agents are above black-box search at equal evaluations" when
    (A − BB) has its interval above 0; "black-box search is above the agents" when it lies below 0; else "level". The same
    three words for A against the gradient ranking and against the direct-effect ranking. Known answers: all 256 heads
    reproduce `join_4`'s `deciding` texts; no heads reproduce `main` alone; the scorer returns the same value for the same set
    twice. Cost: about two instance-hours.
    Run 2026-11-11 (`JOURNAL.md`, "`select_1`"; `results/select_1/combined_metrics.json`): on the 160 test edit items agent_a 0.394,
    agent_b 0.363, surrogate 0.144, random 0.138, gradient top 16 0.356, direct-effect top 16 0.219, all 256 heads 0.594. Printed
    "agents are above black-box search at equal evaluations" (+0.234, 0.175 to 0.294), "level" against the gradient ranking (+0.022,
    −0.031 to +0.078), "agents are above the direct-effect ranking". The search arms, random search and a ridge-surrogate sampler, had
    no table; the table alone gives a set that scores 1.450 on the fit items. The surprise's sentences printed; that agents rather
    than the table are the form to build on needs the table-only scripted search at equal evaluations (step 28; AUDIT f §7).
28. **`select_2`** (added 2026-11-11 after AUDIT f; written before its launch). The missing arm: a scripted search with the same
    evidence table and no language model.
    Part of the mission's sentence tested: "connections found by LLM agents": whether the language model adds anything beyond the
    evidence it is given.
    Conventional version: this is it: what an engineer would script from the table, with a fitted additive model on the scores. Doing
    it: yes, once; `select_1`'s sentence compares agents holding the table with search that had none (AUDIT f §8.1).
    Fourth line: MAIA Table 2 has an agent above an L1-fitted selection; 2603.24647 Table 3 has classical optimizers above pure LLM
    agents at equal evaluations and a hybrid above both; no published test separates the agent from the evidence it is given (research
    pass 9, C; AUDIT f).
    What runs: the same scorer, fit items and budget (60 scored sets per arm), two scripted arms. (direct) the 32 heads with the
    largest direct-effect column; round 1: 20 random sets of 16 from them; a ridge model on head membership; rounds 2 and 3: 20 sets
    each, the top 16 by coefficient and single swaps of it. (columns) round 1: the top 16 of ten rankings the table gives mechanically
    (direct effect; write-difference norm; donor write norm; host write norm; the absolute donor-minus-host difference of each of the
    five attention columns; the sum of those five) and the ten whole layers 6 to 15; then the same ridge model and two rounds of 20
    over the heads of its five best sets. Each arm's final set is its best scored set. Then the read: both scripted sets on the 160
    test items; and agent_a's, agent_b's, the gradient top 16 and both scripted sets on `pair_1`'s 80 fresh edit items.
    Intention: whether two agents reasoning from a table choose better connections than a fixed script given the same table and the
    same number of scored sets. Surprise: the agents are above the better script on both item sets. Then the claim "agents add
    something beyond their evidence" has its first support, and the next step is a task where the gradient ranking is not available.
    If a script matches the agents: the result of `select_1` is about the table and a fitted model, not about agents; say so plainly,
    and the study ends with the write-up.
    Rule (frozen before launch; strict, paired intervals): S is the better scripted arm by fit score, A the mean of the two agents. On
    the 160 test items and again on the 80 fresh edit items: "the agents are above a scripted search with the same table" when (A − S)
    has its interval above 0; "a scripted search with the same table matches the agents" when the interval holds 0; "a scripted search
    with the same table is above the agents" when it lies below 0. "Agents add something beyond the table" needs the first sentence on
    both item sets. Beside them: A against the gradient top 16 on the fresh items. Known answers as `select_1`'s. Cost: about one
    instance-hour.
    Run 2026-11-11 to 12 (`JOURNAL.md`, "`select_2`"; `results/bytegraft/select/select_2_final/out/metrics.json`): S `script_columns`
    (fit 1.804) reads 0.375 on the test items and 0.375 on the fresh items, A 0.378 and 0.344; printed "a scripted search with the
    same table matches the agents" on both (+0.003, −0.059 to +0.066; −0.031, −0.125 to +0.0625); "agents add something beyond the
    table" not printed; A against the gradient set "level".
29. **`select_3`** (added 2026-11-12; written before its launch). Did the head-selection test have room, and what did the agents add
    over a script that lacks their ranking?
    Part of the mission's sentence tested: "connections found ... by LLM agents": whether `select_1` and `select_2` could have
    told a better method from a worse one at all.
    Why now: both tests ended in a tie of agents, a script and the gradient ranking at 0.36 to 0.39 with 16 heads. No run
    measured what 16 heads can reach. The 0.594 of all 256 heads is not that ceiling. If the three methods sit at the ceiling
    for 16 heads, the tie says nothing about agents; the repository's rule is that a comparison is shown to have room before it
    is read (CLAUDE.md, Instruments 5). The stop written into `HANDOFF.md` and `meta/META.md` on 2026-11-12 was the
    coordinator's judgment and rested on this unchecked tie.
    Conventional version: greedy forward selection with a large budget, the standard strong baseline for choosing a subset.
    Doing it: yes, once, as the reference for room.
    Fourth line: no published table gives the best 16-head subset for a cross-model carry; MAIA Table 2 gives its upper
    reference by an L1 fit on balanced data (0.865 against the agent's 0.837), which is the same kind of check.
    What runs: the same scorer, fit items and table. (greedy) forward selection over the 64 heads with the largest single-head
    scores (stored references): 16 steps, each scoring every remaining candidate added to the current set, 904 scored sets;
    its final set is the 16-head set it ends with. (raw) `select_2`'s column script with the six attention-difference rankings
    removed from its first round (the four raw-column rankings, the ten whole layers 6 to 15, and six seeded random sets in
    their place), 60 scored sets: a script of the agents' kind of method without the ranking an agent found. Then both final
    sets are decoded on the 160 test items and the 80 fresh edit items, beside the stored rows of the agents, the gradient
    ranking and `select_2`'s scripts.
    Intention: whether a tie at 60 scored sets is a tie at the ceiling. Surprise: greedy with 904 scored sets reads well above
    0.39 on unseen items. Then the test had room, the three methods left it unused, and the open question is which method
    uses a larger budget best. If greedy reads about the same: the 16-head problem is saturated at about 0.38, `select_1` and
    `select_2` could not separate methods, and the agent claim needs a problem with room (fewer heads, or a unit with weaker
    single-unit signal) before anything is concluded about it. For (raw): if the agents are above it on both item sets, the
    one thing shown for the agents is that they found the attention-change ranking a naive script lacks.
    Rule (frozen before launch; strict, paired intervals; A is the mean of the two agents): room: "there was room above the
    agents" when (greedy − A) has its interval above 0 on the 160 test items and on the 80 fresh items; "the methods were at
    the ceiling for 16 heads" when the interval holds 0 or lies below 0 on both; else "mixed", with both differences quoted.
    Raw script: "the agents are above a script without the attention-change rankings" when (A − raw) has its interval above 0
    on both item sets; "a script without them matches the agents" when the interval holds 0 on both; else "mixed". Known
    answers as `select_2`'s; greedy's fit score never decreases from step to step. Cost: about 1.3 instance-hours.
    Amended 2026-11-12 before launch (the builder's finding): "never decreases" is not a valid known answer, since every set at
    step k has k heads and all additions can lower the score with no defect; it is printed, not required. Greedy's final set is
    the prefix of its path with the highest fit score (at most 16 heads; the shortest on a tie), in place of the 16-head set it
    ends with.
    Amended again 2026-11-12 before launch (pre-launch review `review_2026-11-12_select3.md`, W1 and C1). Greedy's pool is the
    64 best single heads plus the nine heads of the compared sets that lie outside them (73 candidates, 1,048 scored sets): a
    reference for room must be able to reach the sets it is compared with; two of agent_a's heads and four of agent_b's are
    outside the 64, some with negative scores alone. The room sentences, on both item sets with (greedy − A): "there was room
    above the agents" (both intervals above 0); "greedy found no room above the agents" (both hold 0); "greedy is below the
    agents: not a reference for the ceiling" (both below 0); else "mixed". The earlier wording would have printed "at the
    ceiling" when greedy merely fell short.
    Run 2026-11-12 (`JOURNAL.md`, "`select_3`"; `results/bytegraft/select/select_3_final/out/metrics.json`): greedy (1,048 scored
    sets, fit 2.218) reads 75 of 160 and 38 of 80; A 0.378 and 0.344; printed "there was room above the agents" (+0.091, 0.034 to
    0.147; +0.131, 0.050 to 0.2125). script_raw (fit 1.725) reads 51 and 21; printed "mixed" (A − raw +0.059 and +0.081), on lower
    interval ends of 1.7e-18 and 0.0, both 0 in exact arithmetic, from a bootstrap that resamples ins_word and sub_word at the same
    positions; with independent task draws the lower ends are 0.006 at 10,000 draws and the rule prints "the agents are above a script
    without the attention-change rankings" (44 of 50 seeds at 2,000 draws; AUDIT h §2, AUDIT h2). Greedy, whose pool held nine heads
    from the agents' and scripts' sets, is above the agents, the table script and the gradient set on the test items; on the fresh
    items it is above the agents' mean while its intervals against the table script and the gradient set reach 0, and overfitting is
    not excluded there (AUDIT h).
30. **`route_1`** (added 2026-11-12; written before its launch). Is the join's gain re-routing?
    Part of the mission's sentence tested: "does something the host could not get by re-routing what it already carries". The
    sentence names its own control and no run has taken it: every join carried F's attention outputs whole, F's attention weights
    times F's values. `route_1` separates the two.
    Already measured on these cells: on weights, not activations (`NOTES_attention.md`, O17, exploratory, 1,200 published items): S
    23.83, S with F's body attention tensors 21.50, with F's MLP tensors 29.00, with F's whole body 42.33. On activations: none.
    Conventional version: the standard split of an attention head's effect into its attention weights and its value output, each
    patched alone. Doing it: yes; it is the control the mission's sentence names for the one join that works.
    What runs: on `main`, all 256 heads, at the deciding rows, at every decoding step, a 2×2. For each head the contribution is
    W_O · Σ_k A[q, k] · v[k]; the attention weights A are F's or `main`'s, and the values v with their output projection are F's or
    `main`'s. `join` = F's weights and F's values (stored: 95 of 160). `none` = `main`'s and `main`'s (16 of 160). New:
    `weights_only` = F's weights, `main`'s values (`main`'s heads move `main`'s own vectors along F's attention weights);
    `values_only` = `main`'s weights, F's values; `weights_other` = `weights_only` with F's weights from another item of the same
    task (the matched control). Read on the 160 test items and the 80 fresh edit items.
    Intention: whether the one internal join that works is, by the mission's own wording, re-routing. Surprise: `weights_only`
    reaches the join. Then (i) "State of the evidence" (1) is rewritten: the join on shared coordinates is re-routing; (ii) a route
    opens that needs no map between two coordinate systems, because attention weights are indexed by row, not by residual
    coordinates: F's attention weights given to the heads of a separately trained host, where every closed-form map failed; the
    connection to find is then which host head takes which of F's heads' weights, a discrete choice with a local test per pair.
    If `weights_only` gives nothing and `values_only` reaches the join: the join adds what F's heads write, the mission's
    criterion is met on shared coordinates more sharply than shown so far, and an internal join into a separately trained network
    stays closed, because that content needs the coordinate map that failed. If each gives part: the four cells and their
    interaction are reported, and the route in (ii) is tried only if `weights_only` is above `none` on both item sets.
    Fourth line (pass 10, `research_pass_2026-11-12a.md`): not published. Closest: 2604.08524 §6.3 Table 1, the same procedure
    for a steering vector (at every decoding step the steered run is given the unsteered run's attention weights, or its values;
    refusal attack success 0.80/0.85/0.83 steered, 0.74/0.70/0.70 with unsteered weights, 0.06/0.25/0.33 with unsteered values,
    three 2B to 8B models), and 2503.01896 Fig. 6 (one head's attention pattern at a time from an IOI fine-tune of GPT-2 small
    into the original, one-token logit difference, no values-only cell). CMAP (2402.14811) patches whole head outputs only. This
    run adds: a fine-tune's head outputs split into weights and values, all heads, over free-running decoding, on task accuracy,
    with an other-item control. The published prior is `values_only` above `weights_only`; the surprise named above runs against
    it.
    Rule (frozen before launch; strict, lenient beside; paired intervals over task means; both item sets). With d1 =
    `weights_only` − `none` and d2 = `join` − `weights_only`: "re-routing alone reaches the join" when d2's interval holds 0 or
    lies below 0 on both item sets; "re-routing alone gives nothing" when d1's interval holds 0 or lies below 0 on both;
    "re-routing alone gives part of the join's gain" when d1 and d2 are above 0 on both; else "mixed", differences printed. The
    same four for `values_only`, with the words "F's values alone". Control: (`weights_only` − `weights_other`) on both item sets;
    when its interval holds 0 on both, the re-routing sentence gains "and the same from another item's weights". Room: `none`
    0.100 and `join` 0.594 on the test items leave 0.49 between the two outer cells. Known answers (each a stop): the new code
    path with `main`'s weights and `main`'s values reproduces `main` alone (the head outputs within tolerance at every step and
    the stored texts, 20 items); with F's weights and F's values it reproduces F's own output and the stored `join` texts (20
    items); recomputed attention weights sum to 1. Interval ends are rounded to 9 decimals before any comparison with 0.
    Added before launch, from the build (`0e5e4c038`, `NOTES_route.md`). Rows: 91 of the 160 test items and 44 of the 80 fresh
    items have at least one host row whose byte span has no exact match among F's rows (about 0.7% of rows; the deciding row at
    2.8% of test steps). Rule: an unmatched F key row gives its weight to the `main` row that holds its last byte; in
    `values_only` an unmatched `main` key row takes the value of the F row that holds its last byte; a deciding row with no F
    partner keeps `main`'s own output, as in the replace form. Every sentence is printed a second time on the items with no
    unmatched row. No run holds `join` on the fresh items in this form, so the job decodes it.
    Cost: about 44 GPU-minutes with start-up, 0.75 instance-hours (840 decodes at about 2.7 s).
    Outcome (2026-11-12; `JOURNAL.md` `route_1`; read as a go or no-go, not audited): `weights_only` 77 of 160 and 38 of 80,
    `join` 95 and 42, `values_only` 37 and 21, `none` 16 and 7, `weights_other` 0 and 0. Go: the route in (ii) is the build.
31. **`wire`** (added 2026-11-12; a build, not a run). A long-lived scoring service on the separately trained host H where a
    candidate join is a wiring spec (parts: `weights` pairs of host head and F head, `out`, `direct`, `rot`), scored in about
    a second, with a board, a greedy search over candidate parts, and the published head match (attention-map cosine,
    2507.11953 §3.4) as a tool and as the comparison.
    Conventional version: one job per candidate with its own plan entry and review. Doing it: no; ninety minutes per candidate
    is the failure the owner named.
    Intention: a map-free internal join into a separately trained network, which no published method gives without training.
    Surprise: F's attention weights on matched H heads raise H's edit accuracy well above the best output-only wiring (0.325).
    Then stack the output parts on it and search the assignment further. If no assignment found by match, screen and greedy
    moves H: the host's heads do not hold the roles F's weights need, and the next build is the pair that shares more.
    Outcome (2026-11-12; `JOURNAL.md`, the two `wire` entries; engineering stage, not audited): on H, 15 `weights` pairs found
    by greedy search on the whole-answer score read 76 of 160 test and 44 of 80 fresh items alone, 98 and 50 with `out` U; H
    alone 12 and 6; F alone 101 of 160 and 59 of 80 (the joined system with `out` U is below F alone on the fresh items; AUDIT
    i). Given the search's host heads or F heads, the published attention-map match picks partners worth 17 to 27 of 120 select
    items, and 0 when applied to every host head; the search's pairs 57. The first-departure score misled on H and was replaced by `seq`.
32. **`wire` on a host of another model family** (added 2026-11-12; a build). The same `weights` wiring into Pythia 1.4B (GPT-NeoX,
    its own tokenizer, other training data; the repository name is verified at seeding), then a second family.
    Conventional version: a trained adapter between two models (stitching layers; CALM 2401.02412 trains cross-attention
    between an anchor and an augmenting model). Doing it: no; the wiring needs rows matched by byte span and nothing else.
    Intention: two networks of different families joined at run time by attention weights alone, with no training and no map.
    Surprise: the same search finds heads in Pythia that take F's weights and decode the edits well above Pythia alone. Then
    the method is not about OLMo checkpoints, and the next builds are a second family and a second skill. If no pair moves
    Pythia's whole-answer score: read from the pair map and the host-alone numbers what differs, and try the second family
    before concluding.
    Fourth line (pass 10, B): not found. IAM (2507.11953) gives attention matrices between sizes of one family, to save
    compute, and reports the receiver's loss.
    Written 15:05Z, 2026-11-12, before any held-out read on this host. So far (`wire_3c_pythia`, from `de77897d0`): Pythia alone
    decodes 2 of 40 check and 8 of 120 select items (from the search session's start-up, plain decodes; the only select number
    seen before this rule; no wiring had been decoded on any list [AUDIT j]); single pairs score up to +0.264 on `seq` ((10, 9)←(12, 8)); greedy by
    `seq` over the 300 best of 4,608 single pairs (12 F heads × 384 Pythia heads) is at step 11, `seq` 0.784, `exact` 0.4375.
    The wiring that is read on the held-out items is fixed by rule, not by a look at any read: the first 15 pairs of that
    greedy, the same length as on H. One request each on the select, test and fresh lists holds that wiring, Pythia alone, the
    same pairs with S's weights, and the same pairs with F's weights from another item (`wire_3d_pythia`, from `36cde99db`,
    which also checks a crossed spec against a reference written from the definition).
    Outcome (2026-11-12; `JOURNAL.md`, the Pythia entry; recounted by an independent reader, `AUDIT_2026-11-12j.md`): the 15
    pairs read 50 of 120 select, 70 of 160 test and 35 of 80 fresh items; Pythia alone 8, 10 and 3; the same pairs with S's
    weights 11, 8 and 4; with F's weights from another item 1, 0 and 0. F alone 101 of 160 and 59 of 80: the joined system is
    below the donor on both held-out lists. The surprise line holds: the method is not about OLMo checkpoints. Not shown: an
    output-level part on Pythia (no map is fitted for this host); the published byte-level output method; more than one
    donor, skill or search run; the swap task (8 of 40, 1 of 20).
33. **`wire`: the search score covers the closing quote** (added 2026-11-12, 16:10Z; a build). Seen on Pythia
    (`wire_3c_pythia`): the greedy by `seq` went on to 35 pairs (`seq` 0.925, `exact` 0.5625) and that wiring decodes 3 of 120
    select items strict, where its first 15 pairs decode 50. In 61 of the 120 decoded texts of the 35 pairs the text begins
    with the gold answer; in 58 of them the quote is not closed (a newline and the next instruction follow) and the other 3 are
    the 3 right ones [AUDIT j]; the strict rule needs the
    closing (rows: `bench/wire_3c_pythia/out/decodes/laptop--r1794498013511001000_d6e2ba71.jsonl`, spec_index 3). Cause, read
    in the code: the fit items' gold is not strictified (`fit_states`), so `seq` and `exact` never see the closing token.
    Conventional version: choose by decoded accuracy (`greedy --by decode`), about 100 s per candidate against 0.25 s.
    Doing it: no. With the gold taken through the closing, "every gold token is the argmax" makes the greedy decode
    strict-right; the converse fails only when a decode writes the same bytes in other tokens [AUDIT j].
    Intention: a wiring longer than 15 pairs that keeps the closing and decodes above 50 of 120 on Pythia and above 57 of 120
    on H. Surprise: the closing-aware search does not get past the 15-pair counts. Then the 61 was an effect of dropping the
    closing (the answer text and the closing compete), and the next lever is the output-level part on Pythia. If it does get
    past them: the longer wiring is read once on the held-out lists with its two controls, on both hosts.
    Known answer for the new score: on fit items, `exact` per item equals the strict flag of a decode of the same item under
    the same spec; with the gold without the closing it must disagree on a case built for that.
    Built: `540a58da8` (known answer 16; `score_gold` in every board row; `wire_3e_pythia.sh`, `wire_2l_h.sh`). Read by the
    coordinator before launch; one note for the next commit: assert that the gold's own tokens are a prefix of the tokens of
    gold + closing (the present assert sees a merged closing only when the departure is at the last token; not possible for the
    four edit tasks, whose closing begins with a space).
    Rule for the held-out read, written 16:30Z before either session starts. Search: greedy by the new `seq`, from the 15
    pairs on Pythia and from the 15 pairs with `out` U on H, over the earlier candidate files. Two wirings are decoded on the
    select list: the greedy prefix with the highest `exact` (the shortest at a tie) and the whole path. The one with the
    higher select count is read once on the test and fresh lists with its two controls, and only if its select count is above
    the present one (50 on Pythia; 71 on H).
    Seen before the new search (`wire_3c_pythia`, prefixes of the old path on the select list, strict; texts that begin with
    the gold; of those, followed by a newline): 15 pairs 50, 51, 0; 18 pairs 48, 54, 6; 21 pairs 21, 58, 37; 24 pairs 15, 61,
    46; 27 pairs 12, 60, 48; 31 pairs 4, 58, 54 (119 rows fetched). More pairs add about ten right answer texts of 120 and
    lose the closing from the 19th pair on. So the room for a longer wiring on Pythia is about 60 of 120, not the donor's level.
34. **The output-level part on a host of another family** (added 2026-11-12, 16:35Z; a build). On H the `out` part (F minus
    S attention-output differences through the map U, a closed-form map between the two models' vocabulary matrices) took
    the 15 pairs from 76 to 98 of 160. On Pythia no map exists: the tokenizers differ, and the layer counts differ (16, 24).
    Conventional version: a trained linear stitching layer or an adapter between the two models (comparison 4; CALM), fitted
    end to end on task data. Doing it: no. The map is fitted in closed form on the tokens whose byte strings both
    vocabularies hold, with no forward pass and no task data.
    Intention: a host of another family at the donor's level with no training: attention weights for the routing, a
    vocabulary-level map for what the donor writes. Surprise: `out` through a map fitted across two tokenizers adds on
    Pythia about what it added on H (22 of 160). Then the same map is the first route for information the host lacks
    (character-level tasks), which is the build after. If it adds nothing: the two residual spaces are not related
    linearly through shared tokens as H's and `main`'s were, and the values are carried per paired head instead (each pair
    gives matched head outputs under the same attention weights, a paired set to fit from in closed form).
    Known answers: on H the stored texts of `dF_U` and `P1H_proc` still reproduce; on Pythia the map's held-out error on
    shared tokens is below the mean predictor's and the shuffled pairing's; an `out` spec with S as both donors leaves the
    host's logits unchanged, and with the map replaced by the shuffled one the check fails.
35. **`wire`: the loop itself** (added 2026-11-12, 16:40Z; a build; measured costs in `meta/META.md`, the 16:35Z entry). (a)
    Right counts on a list from one teacher-forced pass per item over gold + closing, in place of decoding (a held-out read
    with controls took 55 minutes). (b) Fit states stored under a hash of the code that makes them, and the cache-equality
    checks on 10 items (a session takes 21 to 23 minutes to be ready; a third of the instance-hours since the seventeenth
    read went to starting). (c) The greedy inside the service, rescoring only the leading candidates (74 s per step now).
    (d) Idle stop at 5 minutes; one committed launch command.
    Conventional version: more instances in parallel. Doing it: no; 91 instance-hours remain and the quota is 32 vCPUs.
    Intention: this shows nothing about networks. It makes every later build cheaper: a held-out read in about 2 minutes, a
    session ready in under 8, the search over all 256 donor heads and several hundred scoring items. Surprise: a list's
    teacher-forced count differs from its decoded strict count by more than the items decoded to the same bytes in other
    tokens. Then one of the two paths has a defect and is fixed before another number rests on it.
    Known answers: on stored decoded rows of a wiring (`wire_3d_pythia`, the test list, the 15 pairs: 70 of 160), the
    teacher-forced count equals the decoded count item by item apart from the counted same-bytes cases; the lazy greedy with
    every candidate rescored equals the client's greedy path.

## What is already published, and what is not (research passes 5 to 10)

How this section is used (owner's words 13, `HANDOFF.md` §2, 2026-11-10): a published method is a part to use, not a reason to drop
a step. The test of a step is whether the assembled system does something that was never done, not whether each part is new. So the
lists below are a parts catalogue and a list of comparisons. Parts taken as they are: a class-mean or unembedding direction as the
write (steering); adding a side model's output to the host's logits (proxy tuning) as the simplest wire; head outputs patched from a
fine-tune into its base (CMAP) as the way to carry a skill; binding identifiers and their three signals (position, word, reflexive)
as the recipe for an address; byte-span pooling to line up a byte model and a token model; a probe as the read. What is said to be
published stays said. The target that was never done: two networks with different interfaces and different skills, joined at run
time by a small catalogue of described and tested connections that agents found locally, with no training of the joined system,
scoring above each network alone on one fixed task set, and read against the simple known way of combining two models (choosing
one model per task, or adding their logits).

| claim or method | status | details |
|---|---|---|
| letters in a token, and its first letter, readable from token embedding rows | published: Kaushal and Mahowald 2206.02608; Hiraoka and Okazaki 2402.09808 (the N-th letter at 51.4% by an MLP) | pass 5 §A |
| connectors trained end to end from a frozen donor into a frozen host at several depths | published: CALM 2401.02412 (key-value arithmetic 0.7 and 0.0 to 84.3); C2C, PLatour | pass 5 §C; pass 9 (B) |
| a byte front end trained against a frozen token body | published: Bolmo's Stage 1, which is S | pass 5 §B |
| a variable swapped within one model; two small networks aligned by a swap | published: DAS 2303.02536, binding IDs 2310.17191; Model Alignment Search 2501.06164 (small networks only) | pass 5 §D, §G |
| agents editing one model's weights with no gradients, or moving a fine-tune's change within one lineage | published: the GRAFT post of 8 Nov 2026; Takehi et al. (one localized failure); rule-transplant, 9 Nov 2026 (across architectures it failed without guidance) | pass 5 §E; `LIT_surgery.md` §8 |
| a shared variable swapped between pretrained models of different interfaces; a "which word" variable; the text-against-role test; few connectors found by local tests across a byte/token interface | not found (pass 5; search strings listed, no count stated) | pass 5 |
| unit labels at scale | published for one model: Tigges et al. (detection 0.946 against random text); used to align or connect two models: not found | `LIT_surgery.md` §4a |
| a class-mean direction at the last layer sets the next token | published: Park et al. 2311.03658; Im and Li 2502.02716; at the last row it is proxy tuning's form (2401.08565) | pass 6 |
| another network's state written into a host, no map, no training | published: Ramesh and Li 2501.14082 (last token only; Table 4 above both single models on most pairs, aggregate scores) | passes 6, 7 |
| a per-word state at an item's own rows | published: binding identifiers 2310.17191, 2409.05448, 2510.06182; for word edits, in a byte model, or swapped byte to token: not found | pass 6 |
| a fine-tune's units patched into its base | published: about 5% of MLP neurons, 56 to 134% of the gain (2406.14144, also at every decoding step); head outputs, CMAP 2402.14811 (one-token answer) | passes 6, 7 |
| a probe's letter from a byte encoder written into a frozen subword model | not found: passes 6 and 7, 25 queries | pass 7 |
| a joined system answering what neither model answers | published inside one model (Patchscopes 2401.06102 §5); across models only as aggregate scores (2501.14082 Table 4) | pass 7 |
| hidden states joined across tokenizers, rows matched by characters | published: RISE (Procrustes rotation, averaged at every step); without a map, and for a byte/subword pair: not found | pass 7 claim 1; pass 8 §5 |
| a donor and its base beside a host whose coordinates differ, their per-step difference added through a map, no training | not found as stated: pass 8, 30 queries; parts published: RISE, Ariadne 2610.32581 (GSM8K +1.15), Oozeer et al. 2503.04429, CAST 2510.17902 | pass 8 claim A |
| a map built only from embedding or unembedding matrices, carrying activations | narrowed (pass 8, 12 queries): 2209.02535 §5.2 (replace form, above chance in 3 of 11); Emb2Emb 2503.21073 §6 moves fixed vectors | pass 8 claim B |
| a fine-tune moved to a base that does not share coordinates, no training | published in weight form (pass 8, 13 queries): 2503.20110 §4.2 (GSM8K at stage 1's end 24.4 alone, 24.0 with the stage-2 difference); at inference: not found | pass 8 claim C |
| proxy tuning across tokenizers through a byte interface | published: ByteSampler 2506.14123 §4.4 (Table 8, GSM8K 55.3 base, 51.9 expert, 76.6 proxy-tuned); missed by passes 1 to 8 | pass 8 §8; `LIT_surgery.md` §9 |
| LLM agents that find or build connections between two networks | not found: pass 7 (13 queries), pass 8 (9), pass 9 (7); nearest, evolutionary merging 2403.13187 | passes 7 to 9 |
| character edits at 1B, per task | not found; bounded by BLT 8B Table 3 (spelling 99.9, insertion 7.6), Toppling 2609.00463 Table 6 (91.4 to 98.5 after 500 examples per subtask), ToCAD 2502.08180 and EXECUTE 2505.17784 (8B to 70B, prompting) | pass 9 (A) |
| a frozen 1B token decoder with a byte side network on CUTE edits | not found: passes 5 and 9, 9 queries | pass 9 (A) |
| a training-free join above both parts | published at the logit level (2401.08565; 2506.14123); as an activation join only with the information split over two prompts (2501.14082) | pass 9 (B) |
| an agent matching a gradient baseline at installing a skill | not found; agents won choosing units with a refit (MAIA 2404.14394 Table 2, 0.837 against 0.757); CMA-ES and TPE ahead of pure LLM agents (2603.24647 Table 3) | pass 9 (C) |
| runs whose answer is published (not run): letters held yet edits failed (BLT Table 3); a fine-tune on about 500 examples per subtask (Toppling Table 6); a large-data SFT or LoRA on O (CWUM Table 4); a random donor or equal-size LoRA as a finding (CALM Table 5); proxy tuning as new where the expert has the skill | published | pass 9 (A) to (C) |
| a fine-tune's head outputs split into attention weights and values, each given alone to its base over free-running decoding | not found; nearest: the same split for a steering vector (2604.08524 Table 1: values carry it), one head's pattern on one token (2503.01896 Fig. 6), Q, K, V inputs inside a 2-layer toy (2607.04846 Table 3), weight matrices (2506.20746 §3.3) | pass 10 (A) |
| a donor's attention weights given to a separately trained host to add a skill, no training | not found; IAM (2507.11953 §3.4, Table 1) gives a smaller same-family model's attention matrices to a larger model's heads, matched per head by cosine, to save compute (log perplexity 2.136 to 2.414 or 2.577); Attention Copy trains the receiver (2411.09702 Table 1) | pass 10 (B) |
| matching heads between separately trained transformers | published: attention-map cosine between training runs (2602.16740 §3.2; about 0.70 at layer 5 of 8, 124M models), activation correlation with linear assignment (2403.00986 Alg. 1), weight spectra with Hungarian assignment (TransFusion 2505.22697 §3, the one match that moved a behaviour without training, as a permuted task vector) | pass 10 (C) |

Pass files: 5 `research_pass_2026-11-10b.md`, 6 `research_pass_2026-11-10c.md` (42 queries), 7 `research_pass_2026-11-11a.md` (63
searches), 8 `research_pass_2026-11-11b.md` (48 web searches, 16 arXiv listing queries), 9 `research_pass_2026-11-11c.md` (33 web
searches, 3 arXiv API queries), 10 `research_pass_2026-11-12a.md` (33 web searches, 20 PDFs). The comparisons each pass names as owed are in pass 7 (end), pass 8 §6 and pass 9 (D).

## The work this stands on

- **"Neural Networks Are Already Clean"** (Cammarata, Goodfire, 15 Oct 2026; `LIT_surgery.md` §4, essay read PARTIAL). What we take
  from it is the owner's reading (`HANDOFF.md` §2 item 7): one can work at the level of neurons, groups of neurons and networks of
  neurons and get practical results. We do not assume one neuron has one job; the essay's strongest claim (Qwen3-32B, "roughly 90% of
  neuron poles have one main job", threshold-dependent by its own account) is not used. Our data on P0, the LoRA patch
  (`results/components_1/components_1.txt`; folded gold log-odds at S's first wrong byte, gain 2.185): the change is spread, no term
  carries more than 5.6% of the gain (layer 8 gate 0.122) and the 112 single-term losses sum to about the whole (2.433; key `ranks`);
  groups read cleanly where units do not, all MLP terms 75%, layer 0's attention terms 0.31 against at most 0.09 for any other layer
  (`states.drop_group:*`); a term's effect changes when others are gone (the editor's statement, `compress_pre_1` `notes/final.md`:
  layer 15 up on one item 0.96 inside P0, 0.45 in the 38-term set). Against the essay: no companion paper; an outside audit read 86 and
  83 of 100 gallery signs as one idea by AI labels with no human check (`LIT_surgery.md` §9). This sets way 3 and the unit an agent owns.
  The companion paper came out on 2026-11-10 (Tigges et al., `LIT_surgery.md` §4a, read in full). Its measured form of the essay's
  claim: 47% of poles have one mode, 69% one mode with at least 90% of the effect, a median of 19 subcircuits per pole, and groups of
  2 to 64 neurons that fire together carry what no single neuron does. That is closer to the owner's reading than to one job per
  neuron. What we take: the pole as the unit to read; the gate as condition and the up input as value; strong activations as the
  place to look; its four tests (detection, mode, simulation, synthesis) as the form of a connector's tests; its harness (an
  activation server, a metric on dev items, a held-out read) as the form of our instrument server.
- **"Sparks of Weight-Space Programming"** (Takehi, Teoh, Zhang, Khattab, 2 Nov 2026; `LIT_bytes.md`, `LIT_surgery.md` §8): an LLM
  with a Python kernel and 10 to 50 forward passes, no gradients, fixed Qwen3.5-0.8B with 131,072 weights; edits work on one localized
  failure, and follow-ups put the MATH-500 gain mostly down to a loop fix. The coordinator's reading: a connector is a local object, the
  kind of edit that work showed; our rank-1 query/key write (`gpu_smoke/6` `tool.qk_recipe`: the target row's weight 0.00035 to
  0.00074, a random direction 2.7% of that rise) is one such write measured on a real item.
- **The owner's first idea, `IDEAS.md` I0 (2026-11-05):** "Run the same input through a dynamically encoded byte-level model and a
  token-level transformer decoder, correlate their activations, and have an LLM merge the specific weights needed. No linear
  projection, no gradient learning." Phase 2 returns to it, with phase 1's comparisons, tools, and the finding that S bridges the two.

## What phase 1 leaves that phase 2 uses

The per-item tools (`patch`, `step`, `term_effect`, `term_reads`), the head tools, rank-1 writes with reasons, the editor harness, the
script-mode jobs, scoring on O (`--part otransfer`) and on fresh items (`--part fresh`), and the launch rules (`HANDOFF.md` §8).

## Risks, stated plainly

- Gradient descent sets values better than agents did in phase 1.
- A trained cross-attention connector may win outright.
- The character tasks may be limited by something other than information.
