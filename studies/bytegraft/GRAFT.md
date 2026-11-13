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

(0, the shortest reading, 22:30Z, step 41's outcome; corrected by AUDIT k) Every count below is a host's own copy heads being
pointed. On Pythia a hand-made pointer with no donor weights (F and S still parse the text to set the deciding rows, as in every wiring), all weight on the word to copy next in the same 15 heads, reads 76 of 90
delete, insert and substitute select items against F's weights' 43 (the read the rule names; with the swap items, where that
pointer was known to be weak, 93 of 120 against 50; Pythia alone 8). On these copying tasks the position of the next word is the
answer's content: pointed at it, Pythia's heads copy it. This shows the heads can copy a pointed token; it does not show what
else of the task the hosts hold. A position is what crosses. And no small part of the donor is enough to compute it (step 40).

(0, read this first; the owner, 2026-11-12, 18:53Z, `HANDOFF.md` §2 item 28: "We did not graft at all ... you pretty much ran two
models in parallel. Of course the answer is given by the donor.") This is right. In every join below the donor runs beside the
host at every decoding step, on the same text. No weight is moved; with the donor off the host is unchanged. The donor works
out where to look and the host writes the token from its own content. On Pythia's test list the 15 pairs are right on 12 items
the donor alone gets wrong and wrong on 43 it gets right (AUDIT j §1). What the numbers below show is a channel: a decision made
in one network handed to an unrelated one through attention weights, with no map and no training. It is not a graft. A graft,
from here on: after the work the host does the task with the donor switched off, or the pair does what neither does alone.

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
to 70 of 160 test items and from 3 to 35 of 80 fresh items; S's weights give 8 and 4, another item's weights 0 and 0. With 12
more pairs found by the search once its score covered the closing quote (step 33; not yet read by an independent reader): 76 of
160 and 36 of 80; S's weights 8 and 5; another item's weights 0 and 0. This is
re-routing of the host's own content along the donor's attention weights; on both hosts F alone is above the joined system.

(1) Holds: on shared coordinates the internal join brings the token model to the donor's level, about two thirds of its gain through
the host's own MLP blocks.
The items behind this line, (m), (a) to (d), (n) to (z), each with its file and key: `GRAFT_closed.md`.

(2) Published: the output-level part, proxy tuning (2401.08565; across tokenizers through a byte interface, 2506.14123 §4.4), all that
crossed into separately trained networks before `wire` [2026-11-12: attention weights cross too, (0)].
The items behind this line, (j) and (k): `GRAFT_closed.md`.

(3) Open: the internal part across coordinates [2026-11-12: the routing crosses, (0); what the donor writes does not yet, step
34], the character edits; and what does not hold.
The items behind this line, (l), (g), (i), (e) and the rest: `GRAFT_closed.md`.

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

**The aim (the owner, 2026-11-12, 19:07Z; `HANDOFF.md` §2 item 30).** "I'm trying to identify generalizable compute by doing
things like grafting." A transplant is the test: a computation is generalizable when a network it was never trained with can
use it. The donor running beside the host is the measuring setup, not the product. By that test one piece is identified
(where a few heads look) and one is not (what they write); the compute is not yet isolated, and it is one skill. The swarm is
how the work is to be done, and research pass 11 says where many agents help (work that splits into independent pieces, each
with its own test) and where they do not (one shared result); `SWARM.md` is to be reshaped by that before more is built.

**What we are building (the owner, 2026-11-12, 18:17Z; `HANDOFF.md` §2 item 24).** "Our engineering goal is not to create a
universal method for doing it directly but rather universal methods for coordinating swarms of agents to figure it out. For
example we're not trying to create a glue layer. Or some kind of algorithm. No we are going to a meta layer above. We're
finding a way of coordinating swarms of agents to do it, just like cells."
So the product is the coordination of many agents that find, build and verify a join. The attention-weight wiring of steps 31
to 35 was chosen by the coordinator and searched by a script: it is one join, and it is the first thing a swarm can act on (a
candidate join is data, scored in a quarter of a second, with a shared board). It is not the product.
Scoreboard: a pair of models and a skill the swarm has not seen; the swarm, unchanged, is pointed at it; read: the strict
right count of the join it reaches on the test list, beside the scripted greedy's on the same number of scored specs and the
host alone. Hand-tuning of a join by the coordinator (scales, layer ranges, longer wirings) stops.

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

Steps 1 to 30 (`pointer_1` to `route_1`, 2026-11-10 to 2026-11-12) are closed; each one's question, three lines and outcome are in
`GRAFT_closed.md`, verbatim. Their results are in "State of the evidence".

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
    Outcome, first part (2026-11-12, 17:02Z). On Pythia (`wire_3e_pythia`, all 12 gates true; known answer 16 on the 35-pair
    path: exact 2, strict 2 of 10, no disagreement) the new `exact` follows the decoded select counts along the old path:
    8 pairs 0.29 (decoded 42 of 120), 15 pairs 0.49 (50), 18 pairs 0.46 (48), 21 pairs 0.29 (21), 27 pairs 0.20 (12), 35
    pairs 0.03 (3) (`wire_3e_pythia` board, `score_gold` rows). Scaling the 15 pairs does not help: all at 1.25 gives 0.39,
    at 0.75 0.38, against 0.49; single pairs at 1.5 or 2 give at most 0.51. On H (`wire_2l_h`, 19 gates true) `exact` is
    0.0 for every wiring, including the ones that decode 57 to 73 of 120 select items (15 pairs with `out` U: `seq` +0.511,
    `exact` 0.0). In H's decoded texts the closing is followed at once by a newline (` "\n`); the coordinator's reading, to
    be confirmed at the next start: H's tokenizer holds the closing and the newline as one token, so the gold's last token
    ` "` is never the argmax although the bytes are right. Known answer 16 ran on H for the host alone only and saw ten
    false-and-false agreements, so it could not see this. The H session was stopped at 17:02Z before its search. The fix is
    part of step 35: `exact` and the closing's log-probability are read by bytes, and known answer 16 must see a
    strict-right item on every host.
    Outcome, second part (2026-11-12, 17:53Z; `wire_3e_pythia`, from `540a58da8`; `results/wire_pythia/step33_*`; not yet read
    by an independent reader). The greedy by the new `seq` from the 15 pairs added 12 pairs in 12 steps and stopped
    (`exact` 0.4875 at the start, 0.525 at its best after 6, 0.475 at the end). Select, strict: 15 pairs 50; with 6 more 57;
    with all 12 (27 pairs) 60. By the rule the 27 pairs were read on the held-out lists: test 76 of 160 (del, ins, sub, swap:
    13, 27, 26, 10), fresh 36 of 80 (7, 12, 16, 1); the same pairs with S's weights 8 and 5; with F's weights from another
    item 0 and 0. The 15 pairs read 70 and 35. So the fixed score lets the wiring grow without losing the closing, and the
    gain over the 15 pairs is not shown: +0.0375 (−0.0125 to +0.0875) on test and +0.0125 (−0.0625 to +0.0875) on fresh
    (AUDIT k). Weights pairs alone level off on Pythia near 76 of 160; F alone 101.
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
    Built: `28ea438aa` (`other_u_map` over the tokens both vocabularies spell with the same bytes; `out` at `dense`'s output
    of the host layers named as [F layer, host layer] pairs, `direct` at the final layer norm's input; known answers 19 to
    21; `wire_3f_pythia.sh`). In review before its first run (`review_2026-11-12_wire_out_neox.md`).
    Rule for the held-out read, written 17:10Z before the session starts. Scored on the fit items: the 15 pairs with `out` U
    and with `direct` U at scales 0.25 to 3, `out` U on four ranges of F layers, and the same on the longer wiring of step
    33 if that search has ended. Decoded on the select list: the 15 pairs with `out` U at scale 1, with `direct` U at scale
    1, and the scored stack with the highest `exact`. The one with the highest select count is read once on the test and
    fresh lists, and only if that count is above 50, beside three others: its weights from S with the output part kept, its
    output part alone, its weights part alone.
    Outcome (2026-11-12, 18:34Z; `wire_3f_pythia`, `i-0e5b52f77923e7173`, from `28ea438aa`; `results/wire_pythia/step34_*`; not
    yet read by an independent reader). The map: 41,565 shared tokens; held-out error 0.617 against the mean predictor's
    0.715 and the shuffled fit's 0.741 (on H: 0.561 against 0.665). Alone on the check list `out` U reads 1 of 40 and
    `direct` U 5 of 40 (Pythia alone 2). On the 15 pairs, fit items, `exact`: alone 0.49; with `out` U at scale 1 0.19, at
    0.5 0.54, at 0.25 0.55; with `direct` U at 1 0.44, at 0.5 0.54; a range of F layers at 0.5 adds nothing. Select, strict:
    with `out` U 24 of 120, with `direct` U 44, with `out` U at 0.25 63 (the 15 pairs alone 50). By the rule the last was read:

    | wiring | test 160 | fresh 80 |
    |---|---|---|
    | 15 pairs with `out` U at 0.25 | 77 (17, 27, 26, 7) | 41 (11, 14, 15, 1) |
    | its weights from S, the output part kept | 23 | 6 |
    | its output part alone | 12 | 2 |
    | its weights part alone | 70 | 35 |

    So the surprise line does not hold: through a map fitted on shared tokens the output part at full size lowers the join
    on Pythia, where it added 22 test items on H; at a quarter of its size it adds 7 test and 6 fresh items (against its weights part
    alone +0.044, 0.000 to 0.094, and +0.075, 0.000 to 0.150; the scale was picked among several on the fit and select
    items; AUDIT k). By the plan's
    other branch, what the donor writes is not carried into another family by this map. The per-pair map named there is
    not built: by the owner's order of 18:17Z the next build is the swarm, and such a part would be for it to find.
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
    Built, first commit: `7831a1a49` (`exact` and `seq` by bytes; the `count` request; known answer 16 on 20 fit items under a
    wiring that must show a right item; known answer 22, counts against strict decodes on 20 check items; idle stop 300 s;
    `infra/aws_pg/bg_session.sh`). In review (`review_2026-11-12_wire_count.md`).
    Rule for `wire_2m_h`, written 18:00Z before its launch. First the count is set against the stored decoded counts on H:
    host alone, the 15 pairs, the 15 pairs with `out` U, the 15 pairs from S and from another item, on the select, test and
    fresh lists (decoded: 8, 57, 71, 8, 0; 12, 76, 98, 10, 0; 6, 44, 50, 8, 0). A count further from its decoded number than
    its `other_tokens` plus 2 stops the session. Then step 33's search on H: greedy by `seq` from the 15 pairs with `out` U.
    The prefix with the highest `exact` and the whole path are counted on the select list; the one with the higher count is
    read on the test and fresh lists, only if it is above the count of the 15 pairs with `out` U, by count beside its weights
    from S, its output part alone and its weights parts alone, and by one decode whose texts are stored.    Outcome of the first commit (2026-11-12, 18:36Z; `wire_2m_h`, `i-0a0d51843f3bc2e7d`, from `7831a1a49`; `results/wire/step35_val_*`).
    All 20 gates true; known answer 16 under the 15 pairs with `out` U: by bytes 13, strict 13 of 20; known answer 22: 14
    and 14. The count equals the stored decoded count in all 15 cells: host alone, 15 pairs, 15 pairs with `out` U, from
    S, another item, on select (8, 57, 71, 8, 0), test (12, 76, 98, 10, 0) and fresh (6, 44, 50, 8, 0); `other_tokens` 0 to
    3 per cell. The three lists for five wirings took 7.6 minutes (18:28:38Z to 18:36:14Z); the earlier held-out read of
    four wirings took 55. List reads go through `count` from here on; a decode is kept for a final wiring's stored texts.
    Second commit: `263113073` (fit states stored under a key of the code that makes them; known answers 8 and 9 on 10
    items; the greedy inside the service with known answer 23; the launch command prints every step and checks the
    instance's commit). Not yet reviewed or run.

36. **A second skill, and the host's own abilities under the wiring** (added 2026-11-12, 18:00Z; a build). Moved up at
    20:36Z by the owner's question, `HANDOFF.md` §2 item 41 ("Why does our entire research hinge on a single task?"): its
    first half (the tasks as an argument; `contains_word`, `spell`, `spell_inverse`) is built with step 41 and read right
    after it. All four tasks so far are copying with one change; `contains_word` has nothing to copy.
    Built: `2828f39cb` to `e43117b69` (`--tasks`; lists for every task from the bank's dev set, join_3's items and pair_1's
    fresh ids; Yes/No results store how many golds are Yes and how many Yes answers were written). Review
    (`review_2026-11-12_wire_tasks.md`, 22:00Z): one blocking item. The fit rule keeps items the host gets wrong, so on a
    Yes/No task the fit set takes on the host's bias: a host that says Yes to everything has only No items in its fit set,
    and a wiring that merely flips the answer would climb the fit score and net nothing on a balanced list. Not launched.
    Fix asked: for a Yes/No task the fit items are equal numbers of Yes and No golds on which F is right, whether or not
    the host is; counts on such a task carry right-on-Yes and right-on-No.
    Fixed in `1c0af8c3c` (10 Yes and 10 No fit items on which F writes the gold; the lists hold Yes golds: check 7 of 10,
    select 18 of 30, test 20 of 40, fresh 9 of 20). In re-check.
    Rule for the first read, `contains_word` on H (`wire_2q_h`), written 22:55Z before launch. The service's first-order
    screen gives the 1,500 best single pairs over all of F's heads; they are scored on the 20 fit items; greedy by `seq`
    over the 300 best above 0.01; the wiring read is its first 15 pairs, or all of them if it stops sooner; with no pair
    above 0.02 there is no search and the answer is that no pair moves it. Read once by count on the select, test and fresh
    lists: H alone, the pairs, the pairs with S's weights, the pairs with F's weights from another item, each with its
    right-on-Yes and right-on-No; and one decode of the pairs on the test list. The prediction, made before the read (step
    37's text and step 41's outcome): what crosses is a position, and a Yes or No is not a position, so the pairs do not
    carry this skill. It counts as moved only if, on the test list (40 items, 20 Yes), the pairs are at least 8 items above
    H alone and neither right-on-Yes nor right-on-No is more than 2 below H alone's. Anything less is read as not moved.
    What is at stake: the donor alone reads 0.97 here on `main`'s test items and the token model 0.47 (`join_3`).
    First start (`wire_2q_h`, from `1c0af8c3c`, 22:52Z to 23:06Z): every gate true, then the service exited on its first
    batched sweep (`KeyError: 'kv_batch'` in the new `host_alone` field of a score result); no read. What the start itself
    recorded: H alone decodes 8 of 10 check and 19 of 30 select items (the lists hold 7 and 18 Yes golds, so a host that
    always says Yes would read 7 and 18); F writes the gold on 26 of 30 Yes and 30 of 30 No candidates; H alone is right on
    11 of the 20 balanced fit items. Relaunch after the fix.
    Outcome (2026-11-13, 00:11Z; `wire_2s_h`, from `a0724b3f8`; `results/wire_h_contains_word/`; counts by bytes, the test
    list also decoded with the same result; not yet read by an independent reader). What runs: the whole donor F beside H;
    seven H heads read F's attention weights; H writes Yes or No. Search: the screen's 1,500 pairs scored on the 20 balanced
    fit items, best `seq` +0.034, 54 above 0.02; the greedy stopped after 7 pairs (`seq` 0.113; `exact` 0.75 against H
    alone's 0.55). Read (right; Yes answers written; right on Yes golds; right on No golds):

    | wiring | select 30 (18 Yes) | test 40 (20 Yes) | fresh 20 (9 Yes) |
    |---|---|---|---|
    | H alone | 19; 27; 17; 2 | 22; 34; 18; 4 | 8; 17; 7; 1 |
    | 7 pairs, F's weights | 23; 11; 11; 12 | 27; 13; 10; 17 | 13; 4; 3; 10 |
    | 7 pairs, S's weights | 16; 6; 5; 11 | 18; 4; 1; 17 | 11; 2; 1; 10 |
    | 7 pairs, F's weights from another item | 17; 11; 8; 9 | 22; 10; 6; 16 | 13; 4; 3; 10 |

    By the rule it is not moved: on the test list the pairs are 5 items above H alone, not 8, and right-on-Yes falls from
    18 to 10. The prediction held. What the wiring does is turn a host that says Yes to almost everything into one that
    says No to most things; the same pairs with S's weights or another item's weights do that too. Beyond that turn, F's
    own-item weights keep more Yes golds right than the controls on two of three lists (test 10 against 1 and 6; select 11
    against 5 and 8; fresh 3 against 1 and 3): a small item-specific part, not shown at 40 items (pairs minus another item's weights +0.125, −0.025 to +0.275; equal
    on the fresh list; AUDIT k), far from the donor's own 0.97. So on the one
    task read that is not copying, what crosses through attention weights is close to nothing.
    Second read, the character level: `spell` and `spell_inverse` on H (`wire_2t_h`, from `a0724b3f8`). Rule and
    prediction written before launch (commit `c59d714e2`, 2026-11-13 00:13:22Z; the session's launch began at 00:13:26Z). The same procedure: the screen's 1,500 pairs scored on the fit
    items; greedy by `seq` over the 300 best above 0.01; the first 15 pairs, or all if it stops sooner; no search if no
    pair is above 0.02. Read once by count on the select, test and fresh lists (test: 40 items per task): H alone, the
    pairs, S's weights, another item's weights; one decode of the pairs on the test list. Prediction: not moved. In
    `spell` the letters of a word are inside one or two host tokens, so a pattern moved onto the host's rows can only say
    "look at the word", which the host already does; in `spell_inverse` the answer is a word to be put together, not a
    position to copy from. Moved means: on the 80 test items the pairs are at least 8 above H alone and at least 8 above
    each control. On `main`, F alone reads 0.78 on both and the token model 0.62 and 0.57 (`join_3`).
    First start (`wire_2t_h`, 00:13Z to 00:22Z): stopped at known answer 7, rightly. Of 100 dev items per task 29 qualify
    as fit items on `spell` and 65 on `spell_inverse`; with 40 of each task's items held for the check and select lists,
    fewer than 20 `spell` items qualified outside them and the selection took one from inside (`dev:spell:0001`). No
    read. Fix asked: fit items only from the dev items not held for the lists, fewer when fewer qualify.
    Outcome (2026-11-13, 01:17Z; `wire_2u_h`, from `a794c53f2`; `results/wire_h_spell/`; not yet read by an independent
    reader). What runs: the whole donor F beside H; ten H heads read F's attention weights; H writes the letters or the
    word. Fit items: 19 `spell` and 20 `spell_inverse`, all items H gets wrong. Search: 1,500 screened pairs, best `seq`
    +0.096, 88 above 0.05; the greedy stopped after 10 pairs (`seq` +0.396, `exact` 0.28). Read by count (`spell`,
    `spell_inverse`):

    | wiring | select 60 | test 80 | fresh 40 |
    |---|---|---|---|
    | H alone | 25 (22, 3) | 46 (26, 20) | 12 (6, 6) |
    | 10 pairs, F's weights | 15 (9, 6) | 30 (16, 14) | 11 (6, 5) |
    | 10 pairs, S's weights | 20 (16, 4) | 33 (17, 16) | 11 |
    | 10 pairs, F's weights from another item | 16 (11, 5) | 34 (16, 18) | 11 (7, 4) |

    The decode of the pairs on the test list gives 33 of 80 (16, 17); the count is lower there because 25 items are right
    by bytes in other tokens (spaced letters), so on these tasks a decode is the number to use. Not moved, and worse: the
    wiring lowers H on the test list (46 to 30 by count, 33 by decode), and the two controls lower it as much. The
    prediction held. Why the search still climbed: the fit items are only items H gets wrong, so it never saw the items H
    had right that the wiring breaks (the same fault as on the Yes/No task, where the fit set was then balanced; on the
    edit tasks H was right on too few items for it to show).
    With `contains_word`: on the two kinds of task read that are not copying a word from the prompt, the donor's attention
    weights carry nothing that the controls do not. So far one
    skill: the four word edits. F is also above the token model on other tasks (`join_3`, `main`, 40 items each: contains_word
    0.97 against 0.47, spell 0.78 against 0.62, spell_inverse 0.78 against 0.57), and nothing has been read on what a wiring
    does to the host's answers outside the skill.
    The build: the service takes the tasks that give its fit items and its lists as an argument (any of the twelve), and a
    list of question items (the Jeopardy items of `pair_1`) that a wiring can be counted on.
    Conventional version: a table of all twelve tasks by every wiring and host. Doing it: no. One search per new task on H,
    counts only, and one count of the questions under the edit wiring.
    Intention: whether the donor's attention weights are a general channel for its skills, and whether a joined system keeps
    what the host knows. Surprise: contains_word rises from about half to above 0.8 on H by weights pairs alone, and the
    question count under the edit wiring stays within a few items of H alone. Then a mixed set of edits and questions is
    read once, where the joined system can be above both parts: the host's knowledge with the donor's edits. If
    contains_word does not move, that skill is not in the routing, which says what the character-level build must carry.
    If the wiring breaks the questions, the wiring needs a gate (the join code has one from `pair_1`) before any mixed read.
    Known answers: with the four edit tasks named, the fit items and lists are the present ones, id for id; a task name not
    in the bank stops the start.
37. **What the donor's heads point at** (added 2026-11-12, 18:05Z; an instrument; a study run early because its answer says
    where to build). The same seven or eight F heads are chosen on both hosts, and nothing read so far says what their
    attention weights hold. The service already keeps, per fit item, F's weights moved onto the host's rows for every head
    and the host's own weights at the deciding rows.
    The readout: for a set of F heads and of host heads, at each deciding row, the host row with the largest weight, whether
    the token at that row (or the one after it) is the next gold token, and the row's place in the prompt (the instruction,
    the sentence to edit, the answer so far); per head and task, and per item beside whether the wiring gets the item right.
    Conventional version: a circuit analysis of the fine-tune's edit mechanism by path patching over every component. Doing
    it: no. One readout from tensors already held.
    Intention: whether what crosses is a pointer to the token to copy next, already corrected for the edit. That would say
    why unrelated hosts accept it (they have heads that copy from where they look) and what makes a host a good receiver.
    Surprise: for the chosen F heads the top row holds the next gold token on most deciding rows of all four tasks. Then
    (i) each failing item is sorted into pointer wrong (the donor's side: other F heads) or pointer right and not followed
    (the host's side: which host heads still write the unedited word), and the search goes there; (ii) step 36 gets a
    prediction before its read: a skill moves by weights pairs only if it is a pointer skill, so contains_word (a yes or no)
    and spelling inside one token should not. If the top row is not the next gold token, the readout says where the heads
    do look, and the mechanism is read from that.
    Known answers: on an item where the wiring is the identity (the host's own weights), the host heads' top rows equal a
    plain forward's attention argmax; a shuffled gold makes the pointer share fall to the share expected by chance.
38. **Hosts as different from the donor as the method allows** (added 2026-11-12, 18:20Z; a build; the owner, `HANDOFF.md`
    §2 item 23: "What would surprise me: we can graft 2 completetly differnt models and they/it still works"). A host
    adapter for Llama-type models, then two hosts through it: `HuggingFaceTB/SmolLM2-1.7B` (a third family; in the weight
    cache at `effd688a`) and `deepseek-ai/deepseek-coder-1.3b-base` (a model trained on code; 24 layers of 16 heads, width
    2048; the name and config are verified at seeding).
    Conventional version: stitching two architectures with a trained adapter; or one more English model as a replication.
    Doing it: the third family, yes, once: it is the breadth of the claim. The code model because its training data is of
    another kind.
    Intention: the donor's attention weights carrying its skill into models that share nothing with it but reading text
    with attention. Surprise: the code model, which alone should decode almost none of the edits, decodes a third or more
    of them with the wiring. Then the claim is about attention models in general, and the next host is a much larger one.
    If SmolLM2 takes the wiring and the code model does not: a host needs its own machinery for copying English text, and
    step 37's readout on it says whether its heads follow the pointer. If neither takes it: Pythia and H share something
    these two lack, and the adapter's differences are read first (rotary on all dimensions, 32 heads of 64 dimensions).
    The limit of the method, stated: the host must be an attention model reading the same text; positions are what the
    two share.
    Known answers: the adapter against a small in-process Llama model in float64 (recomputed attention outputs equal the
    module's at every layer; an identity pair leaves the logits unchanged; rotary left out or two heads exchanged must
    fail), and the service's own start-up checks on the real models (1, 6, 13, 14, 15, 8, 9, 16, 22).
    Built: the adapter `8a6cc717c` (against transformers 4.57.3; every check within 3e-15 in float64 on small random Llama
    models) and its integration `af94c9a4a` (per-host configs and dispatch; the map across tokenizers for any host of
    another family; a mode for a host with no known wiring; `wire_4_smollm2.sh`, `wire_5_dscoder.sh`). In review
    (`review_2026-11-12_wire_llama.md`). The code model's pin is `deepseek-ai/deepseek-coder-1.3b-base` at snapshot
    `5c35001666790ef534566439e4976b0c275eeb48`, the repository's `refs/pr/3` (the conversion bot's safetensors file; `main`
    holds only a `.bin`, which the seeder skips).
    Changed 19:25Z, by the owner's aim of 19:07Z (item 30): these two hosts are no longer kept unseen for a swarm. The
    scripted search runs on them now, because "can a network it was never trained with use this compute" is the test the
    owner asked for, and two more such networks are the cheapest answer to it. Other models stay for any later swarm test.
    Rule, written before either session starts (the same as step 32's): 12 F heads (those offered on Pythia) against every
    host head as single pairs; greedy by `seq` over the 300 best with `seq` above 0.01; the wiring read is its first 15
    pairs, or all of them if it stops before 15. Read once by count on the select, test and fresh lists: the host alone, the
    pairs, the pairs with S's weights, the pairs with F's weights from another item; and one decode of the pairs on the test
    list, which also ties the count to a decode on this host. If no single pair raises `seq` above 0.02, there is no search
    and no read, and that is the answer for that host.
    Outcome on the code model (2026-11-12, 20:46Z; `wire_5_dscoder`, `i-0a3233521ff73cd66`, from `af94c9a4a`;
    `results/wire_dscoder/`; not yet read by an independent reader). At inference the whole donor F runs beside the host
    and works out where to look; the host writes the token. All start-up gates true; the checkpoint loaded with its own
    class; alone the host decodes 4 of 40 check and 23 of 120 select items. Single pairs: the best `seq` +0.096
    ((17, 1)←(12, 6)), 191 above 0.02, none above 0.1 (Pythia's best: +0.264). The first 15 pairs of the greedy, by count:

    | wiring | select 120 | test 160 | fresh 80 |
    |---|---|---|---|
    | DeepSeek-Coder 1.3B alone | 23 | 28 | 12 |
    | 15 pairs, F's weights | 53 | 70 | 36 |
    | 15 pairs, S's weights | 22 | 26 | 10 |
    | 15 pairs, F's weights from another item | 5 | 5 | 0 |

    The decode of the 15 pairs on the test list gives 70 of 160, the same per task as the count (23, 15, 23, 9), so the
    count is tied to a decode on this host. The surprise line holds in part: a model trained on code uses the wiring (28
    to 70), but it already did a sixth of the edits alone, so "alone almost none" was wrong. F alone 101 and 59.
    SmolLM2 (`wire_4_smollm2`) stopped at known answers 8 and 9 on a float32 allowance (alone: 9 of 40 check, 36 of 120
    select); relaunched as `wire_4b_smollm2` from `55b416c84`.
    Outcome on SmolLM2 (2026-11-12, 22:26Z; `wire_4b_smollm2`, `i-01e6c0342d8f97b7c`, from `55b416c84`;
    `results/wire_smollm2/`; not yet read by an independent reader). At inference the whole donor F runs beside the host
    and works out where to look; the host writes the token. All 21 gates true (known answer 8: gap 0.0005 under the fixed
    ceiling). Single pairs (12 F heads against 768 host heads): best `seq` +0.063; 77 above 0.02. The first 15 pairs of
    the greedy (`seq` 0.272, `exact` 0.5875 on the fit items; five F heads: (12, 6), (12, 8), (12, 3), (12, 11),
    (13, 12)), by count:

    | wiring | select 120 | test 160 | fresh 80 |
    |---|---|---|---|
    | SmolLM2-1.7B alone | 36 | 38 | 25 |
    | 15 pairs, F's weights | 58 | 86 | 42 |
    | 15 pairs, S's weights | 27 | 43 | 20 |
    | 15 pairs, F's weights from another item | 8 | 12 | 6 |

    The decode of the 15 pairs on the test list gives 86 of 160, the same per task as the count (20, 23, 32, 11). Of the
    four hosts this one does the most alone (38 of 160) and reads the most with the wiring (86); F alone 101.
    The step's surprise line, as it came out: both new hosts take the wiring; neither does "almost none" alone.
39. **The swarm on the `wire` service** (added 2026-11-12, 18:25Z; a build; the product, by the owner's words above).
    Many agents, each with a small territory, act on one shared wiring through the service; no agent and no coordinator
    plans the join.
    - Territory: the failing items of one task, or one layer of the host, or one donor head. An agent reads the decoded
      texts of its items, asks for local readouts (step 37), scores candidate changes, and proposes one small change to
      the shared wiring (add, remove or rescale a part).
    - The rule for a change, enforced by the service: it raises the proposing agent's own count and does not lower the
      count on a shared guard list. A change that passes becomes the shared wiring for everyone.
    - Signals: every agent sees the board and can leave a short note for the others (what it found on its territory).
    - Verification: a different agent re-reads each accepted change on items the proposer did not hold.
    - Where: agents run through the API from an instance, not on the laptop; each has a budget of tool calls.
    Conventional version: one optimiser over the whole wiring (the greedy search we have; or a learned controller).
    Doing it: only as the comparison, on the same number of scored specs.
    Intention: a way of coordinating agents that reaches a working join on a pair it was not designed for. Surprise: on
    Pythia, with no choice made by the coordinator, the swarm reaches the greedy's 76 of 160 or more, and its notes name
    something the script could not see (as the closing quote and the newline token were seen today, by reading rows).
    Then the same swarm, unchanged, is pointed at the unseen pairs of step 38, which is the scoreboard. If it stays below
    the greedy at equal scored specs, as agents did three times as plain searchers (`select_1` to `select_3`): read which
    part failed (territories too small to see the cause; the acceptance rule; no agent able to add a new kind of part) and
    change the coordination, not the join.
    Already measured that bears on this: agents choosing head sets from an evidence table tied a script and lost to a
    greedy with more scored sets (`GRAFT_closed.md`, steps 27 to 29). So the swarm is built around what a script cannot
    do: reading outputs, stating a cause, changing what is searched.
    Known answers: with one agent whose only move is "add the candidate the greedy would add", the swarm's path equals the
    greedy's; a proposal that lowers the guard count is refused; the verifying agent never holds the proposer's items.
40. **How small a part of the donor is enough** (added 2026-11-12, 19:20Z; an instrument and one read; the owner's aim,
    `HANDOFF.md` §2 item 30: "I'm trying to identify generalizable compute by doing things like grafting"). In every join
    so far the whole donor runs beside the host, so the compute that crosses is not isolated: about 8 of F's heads give
    the patterns the hosts use, and nothing says how much of F those heads need.
    The build: the service can switch off named parts of the donor (a head's output or an MLP's output replaced by its mean
    over rows, or by S's at the same row), recompute the chosen heads' attention weights, and count the host under the
    same wiring. Read: each of F's 256 heads and 16 MLPs switched off alone; then every part whose removal changes
    nothing switched off together, in steps, until the host's count falls.
    Conventional version: circuit discovery in one model by path patching, scored by that model's own output. Doing it in
    that form: no. The score here is another network's use of the result: a part of F counts only if a host that was
    never trained with F loses the skill without it.
    Intention: whether the generalizable compute is a small unit. Surprise: a few tens of F's parts are enough for
    Pythia to keep its count. Then that part is attached alone, and it is a graft in the plain sense: the part cannot do
    the task, the host cannot, together they can; and the unit's size is a number for how dense this compute is. If most
    of F below layer 13 is needed: the compute is spread through the donor and is not a unit that can be lifted out; then
    the read with S's parts says which of them had to be fine-tuned, which is where the skill was written.
    Known answers: with nothing switched off the stored count returns (Pythia select 50, H select 57); one of the chosen
    heads switched off changes that head's weights; every part given S's output returns the count of the wiring fed from
    S (Pythia 11, H 8); a part above the highest chosen head's layer changes nothing.
    Built: `55b416c84` (a spec part `donor_off` with heads and MLPs of F's body replaced by their mean over rows or by S's
    value at the same row; a wiring's own head that is switched off reads S's weights or uniform weights; known answers 24a
    to 24d and 25; the float32 gates held to a fixed ceiling of 0.01, float64 checking the logic). In review
    (`review_2026-11-12_wire_donor_off.md`). Not switched off by this build: F's byte encoder, the pooling of bytes into
    rows, the boundary predictor.
    Cost, from the builder's estimate: about 0.5 to 0.8 s per spec per item after a parse of 2 to 3 s per item, so every
    part alone on the select list would take about 6.5 hours. The read is therefore taken in three cheap passes.
    Rule for the read on Pythia (`wire_3h_pythia`, the 15 pairs), written 20:40Z before launch. Counts by bytes. (A) On the
    check list (40 items): nothing off; the 16 heads of each F layer off together; each layer's MLP off; each with the mean
    and with S's value (65 specs). (B) For the layers whose heads' removal (mean) costs 3 items or more, at most six
    layers, each head off alone (mean) on the check list. (C) Switched off together (mean), on the check and select lists:
    every head of the layers that did not matter; plus every single head whose removal cost at most 1 item; plus every MLP
    whose removal cost at most 1 item. The answer read from (C) on the select list: how many of F's 256 heads and 16 MLPs
    can be off at once while the host keeps its count (clean: 50 of 120), and the count it keeps. Forty items resolve a
    change of about 3 items and no less, so (A) and (B) only choose what (C) tests; (C) is the number.
    Review (`review_2026-11-12_wire_donor_off.md`, 20:39Z): one blocking defect. The mean was taken over every row of the
    forward, and in a count that forward holds the gold tokens after the one being predicted, so later answer bytes
    reached the deciding rows; the read would lean toward "not needed". Not launched. Fix asked: the mean over the prompt
    rows only; a wired head that is switched off is dropped from the wiring for that spec. The read waits for it.
    Fixed in `604df2046` and re-checked (the review file's last section, 21:05Z): closed. Amendment to the rule, 21:06Z,
    before launch: the F heads the wiring reads (seven on Pythia) are never switched off, in any pass, because a pair that
    reads a switched-off head is dropped and a fall in the count would then mix "the pairs are gone" with "this part was
    needed". So the read is: which other parts of F do those seven heads need.
    Outcome (2026-11-12, 21:45Z; `wire_3h_pythia`, from `604df2046`; `results/wire_pythia/step40_*`; counts by bytes; not yet
    read by an independent reader). At inference the whole donor F runs beside Pythia, with the named parts of F's body
    replaced; Pythia's 15 pairs read their weights from that forward. Clean: 14 of 40 check, 50 of 120 select (the stored
    count). (A) On the check list, with the heads the wiring does not read replaced by their mean over the prompt's rows,
    one layer at a time: layers 0 to 10 give 5, 9, 6, 6, 1, 9, 6, 0, 5, 7, 6; layer 11 12; layer 12 13; layers 13 to 15 14
    (no change above the highest read head, as it must be). One MLP at a time, by its mean: layers 0 to 10 give 3, 4, 5, 5,
    5, 4, 7, 10, 3, 5, 5; layer 11 12; layers 12 to 15 14. With S's value in place of the mean: heads, layers 0 to 11:
    13, 12, 13, 11, 8, 13, 13, 11, 7, 9, 13, 11; MLPs, layers 0 to 11: 13, 9, 10, 10, 10, 10, 11, 13, 11, 11, 11, 12;
    layers 12 to 15 14 for both. (B) Single heads by their mean, in layers 0, 2, 3, 4, 7 and 8: most leave the count at
    13 to 15; the largest falls are head 4.1 (7), 0.6, 2.0 and 3.4 (10), 7.5 (11).
    (C) did not test what the rule said. The coordinator's script capped the layers "whose heads matter" at six and
    treated every other layer as not mattering, although layers 1, 5, 6, 9 and 10 each cost 5 to 8 items in (A); with
    their heads switched off too the count fell to 2 of 120 (the rule's set, the heads of layers 11 to 15 with the single
    heads of (B) that cost at most 1 and the four MLPs, was not run; AUDIT k). So (C) gives no number for "how many parts can be off at
    once"; the four MLPs above layer 11 off together leave 51 of 120.
    What (A) and (B) say, at 40 items (a change under about 3 items is not resolved): the surprise line does not hold. No
    small part of F is enough. The heads of any one layer from 0 to 10, or any one MLP from 0 to 10, replaced by a
    constant, cost the host a third to all of its count; no single head carries it. What can be switched off is what lies
    above the heads the wiring reads (layers 13 to 15, and nearly all of 11 and 12): about 4 of 16 layers. Replacing one
    layer's parts by the base donor's costs less (0 to 7 of 14 items), with a loss of 3 or more of 14 items at
    the heads of layers 3, 4, 7, 8, 9 and 11 and the MLPs of layers 1 to 6 and 8 to 10, and 1 or 2 at the other layers, which
    is under what 40 items resolve (AUDIT k): the fine-tuning's changes are spread over the stack, not placed in one layer. By the plan's second branch: the compute
    that produces the pointer is spread through the donor and is not a unit that can be lifted out. One caution on the
    mean: a layer replaced by a constant also breaks the donor's reading of the text as such, so "needed" here means
    needed for anything at layer 12, not needed for this skill only; the S rows are the skill-specific read.
    Not run: how much of F can be S's at once (the cumulative form of the S rows).
41. **The boring explanation, tested: a hand-made pointer with no donor** (added 2026-11-12, 20:45Z; a control; the owner,
    `HANDOFF.md` §2 item 40: "how isnt this mind boggling? Is there boring explanation?"). The likely explanation of the
    whole result: the tasks are copying with one change; every host has heads that copy from where they look; the hosts
    fail because those heads look at the next word of the unedited sentence; an attention pattern is a list of positions,
    which any model reading the same text shares; so the donor's pattern points the host's own copy heads at the right
    word. If that is all, no donor network is needed: a script that knows the answer can write the pattern.
    The build: a donor named `oracle` for the `weights` part. At each deciding row its pattern for every wired head puts
    all weight on the host row of the source token that equals the next gold token (the row found by aligning the gold
    answer with the prompt's sentence and instruction; where the next gold token is not in the prompt, the head keeps its
    own weights). It uses the gold, so it is a control and never a method.
    Conventional version: steering a model's attention by hand to test a copy mechanism (attention knock-out and
    attention patching in circuit work). Doing it: yes, once; it is the comparison this result must be read against.
    Intention: which of two stories holds. If the hand-made pointer on the same 15 heads reads about what F's weights
    read (Pythia 50 of 120 select) or more, the finding is that a host's copy heads can be pointed, and F is one way to
    compute the pointer: reuse of a position, not of anything abstract. Surprise: the hand-made pointer reads clearly
    less than F's weights. Then F's patterns carry more than the answer's position (how weight is spread, which heads
    get which pattern), and step 37's readout says what. Either way the next read that matters is a skill that is not
    copying (step 36).
    Known answers: on an item where the next gold token is absent from the prompt at every row, the spec equals the host
    alone; the pointer's row holds the next gold token at every row it sets (checked on the tokens); with the gold
    shifted by one item the count falls to the other-item control's (the failing input).
    Built: `f2cb45be1` (the `oracle` donor; the pointer by a cursor through the sentence, token by token; every result marked
    `uses_gold`; known answers 26a to 26d). Review (`review_2026-11-12_wire_oracle.md`, 21:30Z): one blocking defect, on
    swap items only: the pointer matches bytes with no token boundary, so after the cursor jumps past the first swapped
    word a middle word can land on a wrong token (3 of 25 swap items in the reviewer's simulation; 0 of 25 on each other
    task). It makes the pointer too weak on swap. Rule for the first read, written 21:32Z before launch
    (`wire_3i_pythia`): the same 15 heads and the same 27 heads, with F's weights and with the hand-made pointer, by count
    on the select list; read on delete, insert and substitute only (90 items); swap is printed and not read until the
    pointer is fixed.
    Outcome (2026-11-12, 22:26Z; `wire_3i_pythia`, `i-00c9484695cf55da6`, from `f2cb45be1`; `results/wire_pythia/step41_*`;
    counts by bytes; not yet read by an independent reader). What runs: Pythia, with the same host heads either reading
    F's weights (the donor running beside it) or the hand-made pointer (no donor; it uses the gold). All 26 gates true; the
    pointer is set at 38 of 38 deciding rows of the start-up items; on 20 check items the pointer from the true golds
    counts 12 and from the next item's golds 2. Select list, per task in del, ins, sub, swap order:

    | wiring | del, ins, sub (90, the read) | swap (30, printed) | all 120 |
    |---|---|---|---|
    | Pythia alone | 8 (1, 4, 3) | 0 | 8 |
    | 15 heads, F's weights | 43 (9, 20, 14) | 7 | 50 |
    | 15 heads, hand-made pointer | 76 (21, 28, 27) | 17 | 93 |
    | 27 heads, F's weights | 49 (12, 19, 18) | 11 | 60 |
    | 27 heads, hand-made pointer | 73 (18, 28, 27) | 18 | 91 |

    The first story holds, by a wide margin: the hand-made pointer on the same heads reads far more than F's weights (76
    against 43 of 90), also on swap where the pointer was known to be too weak. On these copying tasks the position of the next
    word is the answer's content, and the host's heads copy the pointed token (this does not show what else of the task
    the host holds; AUDIT k); a position is all that crosses; F is one way to compute that position, and a worse one
    than a script that knows the answer. Everything in state (0) is to be read as: a host's copy heads can be pointed
    from outside, and another network's attention weights can do the pointing, across four unrelated hosts. Whether
    anything other than a position can be reused is not touched by any result so far; step 36 (`contains_word`, where
    nothing is copied) is the next read of it.
    Second read, with the pointer fixed (`2828f39cb`: sources on whole host tokens; the sentence segment searched first),
    `wire_3l_pythia` from `a0724b3f8`; rule written before launch: the same five wirings by count on the select list, all
    four tasks read now. And one sweep that selects nothing: each of Pythia's 384 heads alone with the hand-made pointer,
    scored on the fit items, to see which heads copy from where they are pointed and whether the donor search's 15 are
    among them.
    Outcome of the second read (2026-11-13, 00:52Z; `wire_3l_pythia`, `i-08946604b4f4dd973`, from `a0724b3f8`;
    `results/wire_pythia/step41b_*`; counts by bytes; not yet read by an independent reader). Select list, per task del, ins,
    sub, swap: Pythia alone 8 (1, 4, 3, 0); 15 heads with F's weights 50 (9, 20, 14, 7), with the fixed pointer 94 (21, 28,
    27, 18); 27 heads with F's weights 60 (12, 19, 18, 11), with the pointer 92 (18, 28, 27, 19). With the pointer fixed the
    swap count moves from 17 to 18; the three other tasks are unchanged.
    Each of Pythia's 384 heads alone with the pointer, `seq` on the fit items: 15 heads above 0.1, 60 above 0.02; the best
    are in layers 10 and 11 (head 10.9: +0.501). Of the 15 heads the search on F's weights chose, 11 are the 11 best of the
    384 by the pointer; the other four rank 39, 93, 311 and 374. The 12 heads that search added later rank 12 to 61 but
    one (191). Over all 384 heads the rank correlation between a head's best single-pair `seq` with F's weights
    (`wire_3c_pythia`, the score before the closing was covered) and its `seq` with the pointer is 0.70; 16 heads are in
    both top twenties. So which host heads take the donor's weights is a property of the host that can be read with no
    donor weights in about four minutes: the heads that copy from where they are pointed.
42. **Content across families: a map fitted between any site of the donor and any site of the host** (added 2026-11-13, 00:13Z; a build). What steps 34, 36 and 41 leave: a position crosses with no map; what the donor writes does not cross
    through a map fitted on the two vocabularies (it lowered Pythia at full size), and on a task with nothing to copy
    close to nothing crosses. The one closed-form route not tried across families is a map fitted on the two models' own
    activations at matched rows of ordinary text, which on H (`proc`, one tokenizer) read above the vocabulary map
    (`direct` proc 52 of 160 against `out` U 45).
    The build: a part that writes, at the answer rows, a donor quantity (the residual stream, an attention block's
    output or an MLP's output at a named layer; F's value or F minus S) through a linear map into a named host site, the
    map fitted in closed form (ridge, the weight chosen on held-out rows) on rows of ordinary prompts matched by byte
    span, with no task item and no label in the fit; any donor site to any host site, fitted on request and kept.
    Conventional version: a stitching layer trained end to end on the task, or CALM's cross-attention. Doing it: no. The
    fit is local (two sites, ordinary text) and closed form.
    Intention: whether anything other than a position can be handed from one network to an unrelated one without
    training the pair. Surprise: on `contains_word`, where the wiring carried close to nothing, some donor site through
    a fitted map takes H or Pythia clearly above its controls (the same map fed from S; from another item). Then content
    can cross, the space of site pairs is the first search space in this study that is too large to sweep (16 by 24
    layers, three kinds of site on each side, several scales), and that space is what the swarm and its two baselines are
    first pointed at. If no site pair moves it at any scale on either task family: by closed-form linear maps only
    positions cross between these families, which is the finding, and the swarm's first target is a different pair.
    Known answers: the map from a host to itself is the identity within the fit's error; the map fitted on rows paired at
    random carries nothing (the failing input); a write with S as both donors moves nothing; on H the stored `proc`
    result is reproduced by the new part at the same sites.
    Built: `1d1f69405` (the `site` part; maps by ridge with a bias on question prompts and dev prompts without answers,
    rows matched by byte span, for F minus S fitted from S's site and applied through the linear part; known answers 27a
    to 27e; a `grid` command). In review (`review_2026-11-13_wire_site.md`). One thing recorded and not gated, with the
    builder's reason: whether a write through a map fitted on randomly paired rows moves the host less than one through
    the real map; across families that is the question itself.
    Rule for the first reads, written before launch (this commit's time): `contains_word` on H and on Pythia
    (`wire_2w_h`, `wire_3p_pythia`), then the edit tasks (`wire_2v_h`, `wire_3o_pythia`). The grid: the donor's residual at
    layers 4, 8, 12, 15 and 16 (16 is the final norm's input), as F minus S and as F, into the host's residual at the
    proportional layer and at the final norm's input, at scales 0.25, 0.5 and 1; each spec beside the same spec with S in
    F's place and with another item's vectors. By count on the select list. One spec is then read once on the test and
    fresh lists with the host alone and its two controls: the one with the largest margin over the larger of its two
    controls, and only if on select it is at least 3 items above the host alone and 3 above both controls. Moved, on
    `contains_word`: step 36's rule on the test list (8 above the host alone, neither answer's right count more than 2
    below the host alone's) and 8 above each control. Moved, on the edit tasks: 16 of 160 above the host alone and above
    each control. Prediction: on H, F's last residual through a map into the final norm's input moves the count, because
    that hands over the donor's output state and H is of the family the donor was built from; on Pythia nothing at an
    inner layer moves it; whether the final-input map moves Pythia is the open point of this step.
    Outcome, `contains_word` (2026-11-13, 02:18Z; `wire_2w_h` and `wire_3p_pythia`, from `1d1f69405`;
    `results/site_h_contains_word/`, `results/site_pythia_contains_word/`; counts by bytes; not yet read by an independent
    reader). What runs: the whole donor (F and S) beside the host; at the answer row a donor residual goes through a map
    fitted on ordinary prompts and is added to the host's residual; the host writes Yes or No.
    The maps: on held-out ordinary rows they predict the host's residual with about half the mean predictor's error on
    both hosts (H: 0.47 against 0.90 for layer 15 into the final input; Pythia: 0.39 against 0.81). At start-up, F minus S
    through the fitted map moves H's fit score four times as much as through a map fitted on randomly paired rows at the
    same energy (0.233 against 0.057); on Pythia the two move it alike (0.244 against 0.262).
    H, select list (30, 18 Yes; H alone 19): of 54 specs one passes the rule, F minus S of the donor's residual at layer
    15 into H's final norm input at scale 1: 24, with S in F's place 19 and another item's vectors 17. Read once:

    | H, `contains_word` (right; Yes written; right on Yes; right on No) | test 40 (20 Yes) | fresh 20 (9 Yes) |
    |---|---|---|
    | H alone | 22; 34; 18; 4 | 8; 17; 7; 1 |
    | resid 15, F minus S, into the final norm input, scale 1 | 33; 22; 18; 15 | 19; 8; 8; 11 |
    | the same with S in F's place (a zero write) | 22; 34; 18; 4 | 8; 17; 7; 1 |
    | the same with another item's vectors | 23; 22; 13; 10 | 11; 12; 6; 5 |

    By the rule it is moved: 11 test items above H alone, 11 above the zero write, 10 above another item's vectors, with
    right-on-Yes kept at 18 and right-on-No from 4 to 15; on the fresh list 19 of 20 against 8, 8 and 11. This is the first
    read in which something that is not a position crosses with its controls failing: the fine-tuning's change to the
    donor's late residual, through a closed-form map, carries the donor's Yes or No into H. What it is and is not: the
    write is at the host's output end (the host only reads it out; this is the output-level form, published as proxy
    tuning, here in residual space through a fitted map); H is of the donor's own family (the same architecture, tokenizer
    and training data, separately trained weights); the spec was chosen among 54 on 30 select items and then read once;
    the donor alone reads about 0.97. The prediction named the route (H, the final norm input) and not the form (it said
    F; F minus S is what moves; F through the affine map does not).
    Pythia, select list (30, 18 Yes; Pythia alone 12, it writes No every time): 51 of 54 specs leave it at 12; the largest
    count, the donor's residual 8 as F into Pythia's residual 12 at scale 1, is 18 with its controls at 16 and 17; no
    spec passes the rule, so no held-out read. The open point is answered: the final-input map does not move Pythia at any
    scale. So content crosses through a fitted linear map into a host of the donor's family and not into Pythia, although
    the maps fit ordinary text equally well on both.
43. **Around the first content crossing: how far from the output end, and into which hosts** (added 2026-11-13; reads
    with the `site` part, no new part; the owner's order to explore around a signal). Step 42 found one thing that is not
    a position crossing with its controls failing: on H, the fine-tuning's change to the donor's residual at layer 15,
    through a fitted map into H's final norm input, carries `contains_word`. Written there, the host only reads it out.
    (a) On H, `contains_word`: the donor's residual at layers 4, 8, 10, 12, 13, 14, 15 and 16, F minus S, into H's
    residual at the same eight layers, scales 0.5 and 1 (128 specs), by count on the select list; then the two controls
    for the twelve highest. (b) The step-42 grid for `contains_word` on the two Llama-type hosts. (c) The step-42 grid for
    `spell` and `spell_inverse` on H, read by decode.
    Conventional version: a stitching study, where a trained linear layer joins the lower part of one network to the
    upper part of another and accuracy is read per layer (Lenc and Vedaldi 2015; Bansal et al. 2021). Published for
    networks of one architecture trained on one task, with the layer trained on that task. Doing it in that form: no. The
    map here is fitted on ordinary text with no task loss, and what goes through it is one fine-tune's change, not the
    whole stream.
    Intention: whether what crosses can be written where the host still has layers to compute with it. Surprise: a pair
    whose host site is below H's last quarter of layers passes the rule. Then the join is inside the host, and the next
    build is a task where the host must add something of its own to what it was handed. If only the final input passes:
    what crosses is the donor's answer, read out by the host; that is the output-level form, which is published (proxy
    tuning), here through a fitted map in residual space. For (b): if a Llama-type host takes it, the crossing is not
    about the donor's family and Pythia is the exception to explain; if neither does, a shared tokenizer, architecture
    and training data are what the map needs. For (c): prediction, not moved by any inner site; the final-input write may
    carry single letters.
    Rule, written before launch. (a) Read once on test and fresh, with its two controls: the spec with the highest select
    count among those whose host site is below the final norm input, only if it is 3 above H alone and 3 above both
    controls on select; "moved" as in step 42. (b) and (c): step 42's rule as it stands; for (c) the final read is a
    decode, and "moved" is 8 of 80 above H alone and above each control.
    Added before launch, from the review of `3039c1a35`: step 42's maps were fitted on prompts that included the lists'
    own prompts (without answers), so a map was in-sample at a list item's first deciding row. From `3039c1a35` those
    prompts are left out. The session of (a) therefore also repeats step 42's read (residual 15, F minus S, into the final
    norm input, scale 1, with the host alone and its two controls, on test and fresh) with the refitted maps. If the
    repeat is not "moved" by step 42's rule, step 42's result does not stand.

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
