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

## State of the evidence, 2026-11-11 (after `join_1` to `pair_1`, `q_token_rows`, `srows_1`, `dist_1`, `map_1`, `diff_1`, `diff_2` and `diff_3` Run M)

In order (rewritten 2026-11-11 after `diff_3` Run M; every earlier item and its citations kept, re-ordered, with one new item,
(m)): (1) what holds: the internal join on shared coordinates brings the token model to the donor's level (0.594 on the edit tasks;
F alone 0.631, join − F −0.0375, −0.106 to +0.031), and `main`'s MLP blocks, reading F's attention outputs, carry about two thirds
of its gain ((m), with (a) and (b)); its comparison with proxy tuning in the published byte-level form is owed (a token-readout form
reads 0.256) [corrected 2026-11-11, AUDIT e §8.1]; (2) what is published: the output-level part, proxy tuning (2401.08565; across
tokenizers through a byte interface,
2506.14123 §4.4), which is all that crosses into separately trained networks so far ((j), (k)); (3) what is open: the internal part
across coordinates ((l)), connections found by agents, and the character edits ((g)).

(1) Holds; the comparison with the published method is owed [corrected 2026-11-11, AUDIT e §8.1].

[corrected 2026-11-11, coordinator, the same day] The heading above and item (m)'s last sentence say more than was measured.
Two comparisons are missing or weaker than stated. (i) The donor alone: F reads 101 of 160 on the same edit items (0.631;
`results/bytegraft/join/join_3/out/decodes.jsonl`, condition `F`), the join 95 (0.594); the paired difference is −0.0375
(−0.106 to +0.031). The join brings the token model to the donor's level; it is not above the donor (the interval allows up to 0.106
below; the join's answer equals F's on 104 of 160 edit items) [corrected 2026-11-11, AUDIT e §8.12]. (ii) The proxy tuning arm
(`P2`) is not the published method in its own form. It reads the donors' body outputs through `main`'s final norm and token
unembedding. The published form for mismatched tokenizers combines the models at the byte level (2506.14123 §4.4) and was not
run. If `main`'s next-byte distribution is close to S's (not measured; S's attention outputs at matched rows are close to `main`'s:
the S join changes 26 of 200 texts), that form is about F [corrected 2026-11-11, AUDIT e §8.12], so it would be expected
near the donor's 0.631, not at 0.256. What (m) does establish: the host's own layers carry about two thirds of the join's gain (at
carried rows every head's output is F's, so these are `main`'s MLP blocks) [corrected 2026-11-11, AUDIT e §8.12]
(the direct-write split), and a token-readout form of proxy tuning gives 0.256. What it does not establish: that the join is
above the published method. The byte-expert form of proxy tuning is owed on `main` and at H before any such sentence, and
before any accuracy claim for a connection at H (`meta/META.md`: the conventional method in its own form, first).

(m) `diff_3` Run M: on `main` the replace-form join at the deciding rows reads 0.594 on the edit tasks (`main` alone 0.100); a
direct write of the same landed changes to the final norm's input, with nothing written inside the body, reads 0.263, so the join is
+0.331 (0.250 to 0.4125) above its direct-write control, printed "the body takes part; share 0.329 (0.171 to 0.481)": about two
thirds of the gain come through `main`'s own layers. The writes at layers 0 to 11 have no direct effect (−0.006) and still carry
+0.156 (0.0875 to 0.225) through the later layers. Proxy tuning on body outputs reads 0.256 on the same items and donors; the join
is +0.3375 (0.2625 to 0.4125) above it, printed "the join on main is above proxy tuning on body outputs"
(`results/bytegraft/join/diff_3m/out/metrics.json` `steps.summary.sentences`, `steps.results.diff3.differences`;
`results/diff_3/recompute.json`). What the published output-level method gives on these items was not measured: the arm run, `P2`,
is a token readout of the donors' body states; the donor alone reads 0.631 against the join's 0.594 [corrected 2026-11-11, AUDIT e
§8.2].

What holds. (a) F's attention outputs written into O at matched rows at every decoding step, with no training, raise O on the 12
editing tasks from 0.227 to 0.456 under strict scoring and on the word tasks from 0.175 to 0.630 (`join_3`). Controls (`join_3`): a
no-skill donor matched per layer on the size of its landed change, summed over all carried rows, reads 0.190 by the strict rule and
0.227, equal to O, when the text before the quote is compared; the size at the deciding rows, which carry the gain ((b)), is
answered by `srows_1`: S's write scaled row by row to F's landed size at the deciding rows reads 0.195 on the word tasks against O's
0.175 (+0.020, −0.035 to +0.075; +0.030, −0.025 to +0.085 by the text before the quote), where F's writes at the same rows read 0.625,
and it changes the text on 123 of 200 items (`results/bytegraft/join/srows_1/out/metrics.json` `steps.summary`;
`results/srows_1/recompute.json`) [corrected 2026-11-11, AUDIT b §8.1]; the +0.020 is contains_word alone, where `S_rows`
answers Yes on 35 of 40 (O 15, gold 20), and on the four edit tasks `S_rows` and O are each right on 16 of 160; in size the
control is not weaker than F: at the first step it lands a median 1.21 of `deciding`'s landed size at layers 1 to 15, and at
every step, summed over layers, 1.45 (1.23 to 1.61; different texts after the first divergence;
`results/audit_2026-11-11c/audit_srows1.json`) [corrected 2026-11-11, AUDIT c §8.1]; F's writes
from another item 0.031, the text following that other item on 397 of 480 by difflib
ratio (O alone 42 by the same measure, 41 of them on the two Yes/No tasks) [corrected 2026-11-11, AUDIT b §8.2]
(`results/join_3/other_follows.json`). (b) The writes at the deciding rows, about 3% of the rows, carry 0.93 to 0.99 of
that gain, their last four layers about two thirds (0.66, 0.71; `join_4`). (c) On factual questions the joined answer is mostly the
host's: where the parents differ it equals O's on 82 items and F's on 33 (`pair_1`; `results/pair_1/readouts.json`). On the 132 items
both parents miss with different answers it takes O's on 33 and F's on 15; the no-skill join, which never saw F, equals F's on 18 of
the 218 (`AUDIT_2026-11-11b.md` §3) [corrected 2026-11-11, AUDIT b §8.6]. So the editing
procedure travels with the donor's attention writes and the factual answer stays with the host's shell (`pair_1`, reading 4). (d) A
rank-1 LoRA trained on O with 97,536 rows lands where the untrained join lands: 0.444 against 0.390 over the 12 tasks, 0.545 against
0.595 on the word tasks (`olora_2`); its decodes stop at len(gold) bytes, so it is not fully re-scored strictly (its lead about
+0.033, `AUDIT_2026-11-11.md` §8.18).

(2) Published: the output-level part, the only part that crosses into separately trained networks so far.

Held on a fresh read (`diff_2`). (j) `diff_1`: by its frozen rule every map reads "not readable", because the rule's reference, the
difference form on `main` with no map, read −0.025 on the edit tasks by the strict rule and +0.225 by the lenient one, both under the
0.25 line. With stage 1's end as host, adding only F's difference from S after the host's norm at the deciding rows, through the map
built from the two unembedding matrices and the final norm's gain (`U`), raises the four edit tasks from 0.075 to 0.281 (one of five
map conditions and a no-map baseline read at once, chosen after the run) [corrected 2026-11-11, AUDIT d §8.2] (+0.206,
0.150 to 0.263; 33 items fixed, 0 broken), above the no-map baseline (+0.2375, 0.181 to 0.300) and above the same map on another
item's difference (+0.2375, 0.150 to 0.325, on the subset's 80 edit items), which leaves the host where it was (−0.0125); layers 12 to
15 alone give 0.269. The published vocabulary map (`Upts`, Emb2Emb) and the weight difference (`wdiff`, 2503.20110) take the host to
0.000 (`results/bytegraft/join/diff_1/out/metrics.json` `steps.summary.accuracy_host`, `steps.results.diff.differences`;
`results/diff_1/recompute.json`). It held on the named fresh items and is an output-level addition ((k)).
(k) `diff_2`: on `pair_1`'s 80 fresh edit items `dF_U` raises H from 0.075 to 0.263 (+0.1875, 0.100 to 0.275; 16 fixed, 1 broken), above
the same map on another fresh item's difference (+0.175, 0.0875 to 0.2625), which leaves H where it was (+0.0125); printed "holds"
(`results/bytegraft/join/diff_2a/out/metrics.json` `steps.summary.sentences`, `steps.results.diff2.differences`). On `diff_1`'s 160 edit
items the same vectors written once to the final norm's input (P1H) read 0.294 against `dF_U`'s 0.281, and proxy tuning on the donors'
body outputs through `main`'s final norm and unembedding (P2) reads 0.269 (− `dF_U` −0.0125, interval through 0); `main`'s readout of
the attention-write differences added to H's logits (P1) reads 0.144. Printed: "a direct write to the final norm accounts for it";
"proxy tuning on body outputs reaches it". Item by item the direct write's answer equals `dF_U`'s on 58 of the 160 edit items
(`dF_U` and its late-layer part: 110), so the two reach the same accuracy through partly different outputs: the body adds no
accuracy that is shown (room for about a quarter of the gain), and it changes what is written
(`results/audit_2026-11-11e/audit_diff23.json` `differences` "A:dF_U - A:P1H", "A:dF_U - A:dF_U_late") [corrected 2026-11-11, AUDIT
e §8.10]. The same map carries the gain into two more separately trained networks with the same
tokenizer: the 50% and 10% public stage-1 checkpoints, whose 112 weight matrices also have cosines within ±0.006 with `main`'s
(+0.225, 0.169 to 0.281; +0.175, 0.119 to 0.231; each following the item; printed "reaches";
`results/bytegraft/join/diff_2b/out/metrics.json` `steps.results.diff2.hosts`). A rotation fitted on landed attention writes
(`dF_proc`) carries +0.150 (0.094 to 0.2125), above no map and following the item, 0.056 below `U` (`steps.results.diff2.rotation`;
`results/diff_2/recompute.json`). So on this pair the join into a separately trained network is an output-level addition (P1H); a
token-readout form of proxy tuning (`P2`) reaches the same accuracy, and the published byte-level form was not run [corrected
2026-11-11, AUDIT e §8.9]; proxy tuning across tokenizers through a byte interface is published (2506.14123 §4.4). What `diff_2`
adds is narrow: the expert pair is a
byte-level model and its own earlier checkpoint, read through a token model's final norm and unembedding, on word editing; a new use
of a published method, not a new method.

(3) Open: the internal part across coordinates, connections found by agents, the character edits; and what does not hold. The
character edits do not hold at 1B by composition: spelling, editing the letters and rebuilding the word read 0.050 (F) and 0.006 (O),
below the direct route in F (`results/bytegraft/chain/chain_2/out/metrics.json` `steps.results.chain`). Exploratory: at stage 1's end a
residual-stream rotation at layer 11 raises H on the edit tasks from 0.075 to 0.194 (+0.119, 0.069 to 0.169), +0.0875 (0.0375 to
0.1375) beyond a direct write of the same vectors, not shown to follow the item on 80 items (+0.050, −0.025 to +0.1375); one arm of
five (`results/bytegraft/join/diff_3h/out/metrics.json` `steps.results.diff3.differences`).

What does not hold. (e) Above both parents: no arrangement tried is above F alone on CUTE plus questions; two-set means: O's shell
with F's writes 0.389 against F's 0.460 (`pair_1`), F with O's early rows 0.362 against F's 0.469 (`q_token_rows`); the better parent
per set 0.4975 (`pair_1`). (f) "Contains this letter" as something only the joined system does: on words of 1 to 3 letters the join
is right on 18 of 19 against O's 9 (`join_3`). On words of 4 or more letters it is uncertain: 16 against 8 on 20 rare dev words under
the loose rule, 16 against 11 on `join_3`'s 21, 10 against 11 on `pair_1`'s 20 fresh words; pooled 42 against 30 of 61 (a pool that
mixes the loose and strict rules); `join_3`'s and `pair_1`'s rates do not differ beyond chance (Fisher p = 0.11) (`JOURNAL.md`, note
under `pair_1`; `AUDIT_2026-11-11b.md` §4) [corrected 2026-11-11, AUDIT b §8.5]. A LoRA on O reads 0.76 on it (100 dev words of 4 to
9 letters, scored on the first len(gold) bytes, the loose rule); on `join_1`'s 20 of these items the LoRA and the join both read 16
of 20 (`olora_2`, `lr3e-4.results.{dev_1200,join_items}.all_items.accuracy.all.lora`) [corrected 2026-11-11, AUDIT b §8.11].
(g) Character edits: every strict read of
the four, for every model and join of this study, is at or below 0.25 (F alone on ins_char, `join_3`); the LoRAs read at most 0.20
even by the loose rule (`olora_2`; phase 1: "The principle"). (h) The match connection is a probe's answer written by the host
(`AUDIT_2026-11-11.md` §8.12). (i) A no-map join beyond `main`: unrelated text at the three earlier public checkpoints tried
(`dist_1`; the 24 stage-2 checkpoints between stage 1's end and `main` were not tried) [corrected 2026-11-11, AUDIT c §8.4].
With stage 1's end (0.988 of `main`'s steps, by the model card's account; `main` is not byte-equal to any public branch)
[corrected 2026-11-11, AUDIT c §8.3] [by its weights H is not on `main`'s run as stored: every weight matrix has a cosine within
±0.002 with `main`'s, and no linear map relates the two models' embeddings (`diff_1`; AUDIT d §4); the step share is the branch
name's] [corrected 2026-11-11, AUDIT d §8.4], the 50% and the 10% checkpoints as host, joined to F and joined to S read 0.000 on the
word tasks, while each host alone reads 0.170, 0.140, 0.115 (`results/bytegraft/join/dist_1/out/metrics.json` `steps.summary.dist`);
a word of 4 or more letters of the item's sentence appears in at most 3 of 200 joined texts (`results/dist_1/recompute.json`).
By its weights the public stage-1 checkpoint is a separately trained network relative to `main`: all 112 body weight matrices have
cosines within ±0.002 with `main`'s, and the embedding and unembedding fits explain about 24% and 29% of the variance around the
mean row (`results/bytegraft/join/diff_1/out/metrics.json` `steps.results.diff.host_facts.tensors`, `steps.diff_fit.tokens.E`,
`steps.diff_fit.tokens.U`; `results/audit_2026-11-11d/audit_diff1.json` `weights`, `fits`). Which public statement is wrong, the
branch name, the model card or a shared run, is not settled (AUDIT d §4).
Nor shown through a closed-form per-layer linear map of the attention outputs in the replace form (`map_1`): with stage 1's end as host,
F through the maps reads 0.000 (fitted on question prompts) and 0.045 (fitted with the task format; 0.115 by the text before the
quote), S through them 0.120 and 0.110, and `main`'s own writes through them 0.105, below the host alone's 0.170, with the text
changed on 194 of 200 items (`results/bytegraft/join/map_1/out/metrics.json` `steps.summary`, `steps.results.map`;
`results/map_1/recompute.json`). The replace form fails on fidelity before the skill is in question: S, whose writes on `main`
change 26 of 200 texts, changes 192 of 200 through the question-fitted maps (165 through the task-format maps) on the matched rows.
After the host's norm, at the first step and averaged over layers, the mapped writes of S and `main` differ from the host's own
write by 1.00 times its size through the question-fitted maps and 0.42 through the task-format maps, against 0.60 for F's whole
correction on `main`. The relative errors before the norm are 0.56 and 0.21; the 0.21 is largely in-sample, because each word task's
few-shot lines are in the task-format fit text (`results/audit_2026-11-11c/audit_map1.json` `fidelity_after_norm`,
`texts_differ_from_alone`; `results/audit_2026-11-11c/audit_dist1.json` `hosts.main.texts_differ_from_alone`) [corrected 2026-11-11,
AUDIT c §8.10]. So `map_1` does not count as a test of whether a linear map carries the skill: the maps fail their identity pair
(`main`'s own writes through them) and no positive control fired on the real models [corrected 2026-11-11, AUDIT c §8.9], [corrected
2026-11-11, AUDIT c §8.10]. (l) An internal join into a separately trained network: not shown. At stage 1's end the gain that
crosses (`diff_1`, (j)) is accounted for by a direct write to the final norm: the same vectors added once at its input, with
nothing written inside the body, read 0.294 on the edit tasks against `dF_U`'s 0.281 (`results/bytegraft/join/diff_2a/out/metrics.json`
`steps.results.diff2.differences` `dF_U-P1H` −0.0125, −0.075 to +0.050; the share the direct write gives 1.06, 0.76 to 1.46,
`results/diff_2/recompute.json` `share_P1H`). Item by item the direct write's answer equals `dF_U`'s on 58 of the 160 edit items
(`dF_U` and its late-layer part: 110), so the two reach the same accuracy through partly different outputs: the body adds no
accuracy that is shown (room for about a quarter of the gain), and it changes what is written
(`results/audit_2026-11-11e/audit_diff23.json` `differences` "A:dF_U - A:P1H", "A:dF_U - A:dF_U_late") [corrected 2026-11-11, AUDIT
e §8.10].

Against the plan's premise at this size. Information a host lacks can be handed over as text where the input can be changed: the word
written letter by letter gives O 25 of 25 on spelling, which is copying the gold (bench question 1; AUDIT §8.20). A procedure can be
had by using the donor itself: F alone 0.510 against the join's 0.456 (`join_3`). A join earns its place only where a procedure must
run on the host's own knowledge in one pass; on this pair F's knowledge trails O's by 7.5 points only (`pair_1`; 400 Jeopardy questions
in five categories, O's lead from two of them: literature 44 against 23 of 83, word origins 27 against 16 of 70)
[corrected 2026-11-11, AUDIT b §8.7]. The the join into a separately trained network is an output-level addition (P1H); a
token-readout form of proxy tuning (`P2`) reaches the same accuracy, and the published byte-level form (2506.14123 §4.4) was not run
[corrected 2026-11-11, AUDIT e §8.9]. The output-level route costs level: 0.200 to 0.281 on the edit tasks at the
three stage-1 hosts (`diff_1`, `diff_2`), against about 0.60 for the replace-form join on `main` (96 of 160,
`results/audit_2026-11-11c/audit_dist1.json` `hosts.main.accuracy.strict`) and 0.63 for F alone (101 of 160,
`results/bytegraft/join/join_3/out/metrics.json` `steps.results.scoring.strict.accuracy.word.F`).

Untested. Connections found by agents (research pass 7 found no published instance; its comparison is black-box search at an equal
number of evaluations; `research_pass_2026-11-11a.md` §5, §8). Whether a host's body takes part in the join on `main`: no direct-path
control was ever run there (AUDIT §8.9 on `heads_1`; `join_4` put about two thirds of the gain in the deciding rows' last four layers);
step 23.

## Hypotheses, each with what refutes it

- **G1.** A word's middle letters (positions 3 to n−2, words of 6 or more letters) are not readable from O's rows or S's body rows
  at any layer as well as from the byte encoder's per-byte states, on lemma-disjoint held-out words (`letters_1`). Presence and first
  letter are known to be readable from token rows (Kaushal and Mahowald 2206.02608; Hiraoka and Okazaki 2402.09808: the N-th letter at
  51.4% by an MLP). Refuted if the middle letters read as well from the body as from the encoder.
  Outcome (`letters_1`, 2026-11-10; `results/bytegraft/probe/letters_1/out/metrics.json` `best`, `JOURNAL.md`): not refuted. Middle letters
  read 0.948 (S) and 0.976 (F) at their own byte, 0.13 and 0.15 from the encoder's state at the word's last byte, 0.15 to 0.17 from the
  last row of S, F and O and 0.13 to 0.18 at every layer (most frequent letter 0.12). One carrier, one seed; the control's 0.95 line was a round number.
- **G2.** Connectors from the encoder's per-byte states into the body raise the character-level tasks above the best in-host LoRA of
  equal stored numbers. Refuted if the LoRA matches them, or if a connector trained end to end with the same numbers and data cannot
  do it either.
  Outcome so far (2026-11-11; "State of the evidence", (d) and (g)): not shown; the connector planned for the character edits
  (`connector_2`, first steps 7) was not run, no strict read of them is above 0.25, and the LoRA trained on O lands where the join lands.
- **G3.** Connectors found by local tests, one channel per agent, reach a stated share of what the same connector reaches when trained
  end to end, with less data. Refuted if far below; the share is fixed before the run.
- **G4.** The stored numbers and examples a graft needs per point of ability carried grow with the distance between the two networks
  (same body; S against F; another lineage). Refuted if flat.
  Outcome so far (`dist_1`, 2026-11-11; `results/bytegraft/join/dist_1/out/metrics.json` `steps.summary.dist`): the first measured
  point is all or none. The no-map join carries F's skill on `main` (skill part +0.445) and gives unrelated text with every earlier
  checkpoint tried as host (stage 1's end, 50%, 10%; skill part 0.000; each host alone 0.115 to 0.170). [by its weights H is not on
  `main`'s run as stored: every weight matrix has a cosine within ±0.002 with `main`'s, and no linear map relates the two models'
  embeddings (`diff_1`; AUDIT d §4); the step share is the branch name's] [corrected 2026-11-11, AUDIT d §8.4]. The curve with a map
  is step 20. With a closed-form per-layer linear map at the attention outputs, in the replace form (`map_1`), the skill part at
  stage 1's end is still not above zero: F − S through the maps −0.120 (−0.15 to −0.09), and −0.065 strict, +0.005 lenient through
  the task-format maps (`results/bytegraft/join/map_1/out/metrics.json` `steps.summary.differences` `F_map_minus_S_map`,
  `F_mapT_minus_S_mapT`; `results/map_1/recompute.json` `differences.lenient`). The map's own fidelity control fails: `main` through
  the maps reads 0.105 against the host alone's 0.170 (`main_map_minus_O` −0.065, −0.12 to −0.01). So this readout does not count as
  a test of whether a linear map carries the skill: the map fails its identity pair, and no positive control fired on the real
  models. On the four edit tasks F and S through the question-fitted maps are each right on 0 of 160 (the host alone 12), so the
  skill part sits at the instrument's floor; the −0.120 is contains_word, where F through the maps writes "The"
  (`results/audit_2026-11-11c/audit_map1.json` `right_by_edit_task`, `contains_word`, `texts_differ_from_alone`) [corrected
  2026-11-11, AUDIT c §8.9]. With the difference form at the deciding rows (`diff_1`; exploratory, its frozen rule reads "not
  readable"), the map built from the two unembedding matrices raises the host on the edit tasks from 0.075 to 0.281 (exploratory:
  the frozen rule printed "not readable"; one of five map conditions and a baseline, chosen after the run) [corrected 2026-11-11,
  AUDIT d §8.8], and the weight-difference arm breaks H: its texts are degenerate (19 distinct answers over the 160 edit items, " I
  can" repeated; contains_word answered "I" on 35 of 40; `results/audit_2026-11-11d/audit_diff1.json` `texts.wdiff_H`). Adding F −
  S, a difference made in `main`'s weights, to weights uncorrelated with `main`'s is not a transfer between related checkpoints, so
  2503.20110's setting does not apply [corrected 2026-11-11, AUDIT d §8.7]. Per tensor (`steps.results.diff.host_facts.tensors`):
  every weight matrix of the 16 layers (q, k, v, o, gate, up, down) has a cosine within ±0.002 of 0 between `main` and H, and H's
  Frobenius norm is 0.37 to 0.65 of `main`'s (median 0.53); the identity map's transport cosine is 0.001. So the relative distance
  1.106 is that of nearly orthogonal matrices, one about half the other's size, not a small change (`results/diff_1/recompute.json`
  `tensor_kinds`). Nor is it a change of basis: a permutation or rotation of the residual stream would make the embedding and
  unembedding fits exact, and they explain about 24% (`E`, held-out 0.859 against the mean row's 0.984) and 29% (`U`, 0.561 against
  0.665) of the variance around the mean. So H behaves as a separately trained network with `main`'s architecture and tokenizer; it
  is not shown to be an earlier point of `main`'s run, and 0.988 of `main`'s steps is a label, not a distance
  (`steps.diff_fit.tokens`; AUDIT d §4) [corrected 2026-11-11, AUDIT d §8.3].
  Outcome by the measured relation (after `diff_2`): on `main`, which shares F's and S's coordinates, the internal replace-form join
  carries the skill (skill part +0.445, `dist_1`); on three public stage-1 checkpoints, each by its weights a separately trained
  network (112 weight-matrix cosines within ±0.006 against `main`'s), only an output-level addition is shown: `dF_U` raises the edit
  tasks by +0.206 (stage 1's end; +0.1875 on fresh items), +0.225 (50%) and +0.175 (10%), and at stage 1's end the same vectors written
  once to the final norm's input do as well (`results/bytegraft/join/diff_2a/out/metrics.json`, `diff_2b/out/metrics.json`
  `steps.results.diff2`). The curve G4 asks for, against a distance, is not measured: the hosts are not points at known distances
  from `main`. The measured quantity for the distance axis is now the internal part (the join minus its direct-write control): +0.331
  on `main` (`diff_3` Run M; `results/bytegraft/join/diff_3m/out/metrics.json` `steps.results.diff3.differences` `deciding-PD`); not
  yet measured at any other host.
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
  procedure's state. A site (a subspace at a layer, over inputs) is in one regime, told by cheap tests before it is described or changed.
  Linear: effect proportional to size, changes add, a rescaled random sample keeps it. Curved: fewer dimensions along the set than a
  linear fit needs; the straight midpoint of two values breaks the behaviour, a real intermediate does not. Memorized: the effect sits
  on few items, not on held-out ones. One unit: one neuron carries most of the direction. Procedure state: a swap between two inputs
  moves the behaviour as predicted (`pointer_1`). Read so far: F − S fails the linear tests on S (half gives 7.67 of 30.50 points;
  attention and MLP halves interact, +1.13 of 3.00 log-odds; a rescaled 1% sample 0.00; `HANDOFF.md` §0 (a)); P0 is additive (single-term
  losses 2.433, gain 2.185); the editor's patch from S gives 6.25 of 11.92 points on O at half strength, 25.58 at 1.5 (`o_transfer_3`);
  F spells words just outside its training list as well as inside (68.0, 68.0, `SPEC.md` §2.0): a procedure. One behaviour, two regimes.
  Caution: accuracy is a threshold; dose reads are not on log-odds. Predictions: (a) no one regime covers a task's sites (refuted if one
  description covers nearly all the effect at every site); (b) the diagnosed regime predicts which change works (rank-1 where linear, a
  swap at a procedure's state, a per-case edit where memorized; refuted if success ignores it; phase 1's whole neurons were the wrong
  unit for an additive rank-1 change); (c) a constrained refit moves computation into an easier regime, checked by a swap or transfer
  (P0 against F − S). Graft: a connector's form matches the regime at source and sink; `pointer_1`, `swap_1` check that two local
  descriptions agree where they overlap. Unchecked: per-site regime diagnosis (2301.04709 abstract only; non-linear features, manifolds).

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
   Not feasible on one L40S under the fp32 rule: with the host in fp32 and the S control resident, no configuration fits the 44.70
   GiB (the three models hold 55.62 GiB even with both donors in bf16; `FEASIBILITY_pair2_2026-11-11.md` §3).
3. Another lineage: a byte front and back end on a body it was never trained with.
   The public stage-1 checkpoint tried as host is another body: its weight matrices are uncorrelated with `main`'s, and no linear
   map relates their embeddings (`diff_1`) [corrected 2026-11-11, AUDIT d §8.4].

## How we size work

- An experiment is chosen for how much one cheap run can decide: answers large and near yes or no at small size (does one connector
  move a character task from about 5% to above 30%), in GPU-minutes and single dollars.
- No large confirmation campaigns: phase 1's pre-registered 200-hour plan (tag, real-seed build, stage A, rounds) is not run. A result
  is protected by a known-answer check, one matched control and one read on fresh items, not by scale.
- An effect that needs thousands of items to see is "too small to matter here"; every step states its cost and what it would change
  before it runs, and a step that cannot change the next decision is not run.
- The standards stay: no bug reaches a claim; the strongest conventional comparison in the field's own form; numbers with file and key.
- With few items the risk is selection, not noise: a layer, point, gain or cell is chosen on a fit half and read on a test half, and
  the rule that turns numbers into a sentence is written before the run. An effect that is not near all-or-none is marked
  exploratory and is not built on until its next test.
- A task's number is quoted only with the strict scoring rule (decoded through the closing quote); the loose rule (the first
  len(gold) bytes) scored a copy of a word as deleting its last letter (AUDIT_2026-11-11).
- A join is scored by both the strict and the lenient rule (the text before the first quote, stripped, against the stripped gold)
  when a condition can drop the closing quote: the strict rule alone read `F_mapT` 0.065 below `S_mapT` where the lenient read is
  level (+0.005), because `F_mapT` answered contains_word without the closing quote on 14 items (`map_1`).
- A known answer is listed with the input that makes it fail. One that any loaded model passes is called a code check, not
  evidence of what was loaded: `dist_1`'s 17 to 20 (names and shapes equal `main`'s, the state root differs, the host's own heads
  give its own tokens, the empty set gives its own tokens) print true for a wrong revision, random weights or a mix of `main` and
  the revision (AUDIT c §2, §5).
- A rule is written into `GRAFT.md` before launch, not only into the job code: `map_1`'s was frozen in the job code and
  `NOTES_join.md` at `8729b1975` (11:54:19Z), 86 s before the EC2 launch (11:55:45Z), and GRAFT step 20 held none (AUDIT c §3).
- A reference used as a threshold is itself checked by both scoring rules before it is frozen, on stored rows where they exist.
  `diff_1`'s R (the difference form on `main` with no map) had no stored rows; its line, 0.25, was taken from `dist_1`'s replace-form
  join. R read −0.025 by the strict rule, lowered by joined texts that end before the closing quote (93 of 200), and +0.225 by the
  lenient one; both are under the line, so a clear result elsewhere in the run is unreadable by its own rule.
- A literature pass searches the conventional method's own name joined with each property of our setting (here "proxy tuning" with
  "byte-level" and with "different tokenizers"). Eight passes searched hidden-state variants and missed the direct one, published as
  byte-level proxy tuning (2506.14123 §4.4).
- No replications (the owner's order, 2026-11-11: "When we do a literature search, we need to make sure we also pull the details
  of their experiments so we don't replicate them. We really are short on resources and time to be doing replications."). A
  literature pass returns each close paper's experiments, not only its claims: models, data, metric, the numbers in its tables,
  its controls. Every step's three lines then carry a fourth: the closest published experiment and what this run adds to it
  ("differs in X"). A run whose answer is in a published table is not run. The strongest conventional method goes into the first
  run of a new line of work, not the last: proxy tuning was listed as owed since pass 7 and was run after `map_1` and `diff_1` had
  built on the new form (3.97 instance-hours over the three runs; `meta/META.md`, first entry).
- A comparison sentence names the method's published form and the donor-alone number beside it: `diff_3` Run M was reported as above
  proxy tuning from a token-readout form (`P2`) and without the donor-alone row (F 0.631 against the join's 0.594; AUDIT e §1).
- A host is described by a measured relation to the donor's base (weight cosines, a fit error), not by its branch name or step
  count: `dist_1` and `map_1` were framed as distance along one run from the branch names alone, and `diff_1`'s weights show the
  stage-1 checkpoint uncorrelated with `main` (cosines within ±0.002; AUDIT d §4).
- A task read from a sample is quoted with the sample's make-up beside it; contains_char read 0.85 on a sample half made of 1 to 3
  letter words and 0.50 on fresh words of 4 or more letters (`pair_1`).
- A size-matched control is matched where the effect is carried: `join_3`'s was matched on the norm summed over all carried rows, of
  which the deciding rows hold under 1% (AUDIT b §1).
- A correction is held to the same standard as a claim: the contains_char correction after `pair_1` said more than three samples of
  about 20 allow (AUDIT b §4).
- The loop is measured and its slowest part is fixed (owner's words 12, `HANDOFF.md` §2). Measured on 2026-11-10, 20:20 to 21:45Z:
  a new question cost one new job file each time, about 35 minutes to build, 11 to 21 to review, 10 to 16 to fix, sometimes twice;
  `connector_1` waited 73 minutes between "built" and its first GPU second; two builds waited 16 and 37 minutes for one of the two
  agent slots; the GPU ran 12 of 66 minutes. Every first review found an error that would have made a reported result wrong
  (`rand_1` one, `connector_1` four, `tails_1` three), so the review stays. What changes: step 8 below, and the verdict rules and
  known answers go into the build brief, not into a second review round.

## First steps, cheapest first, each with its three lines

1. **`pointer_1`** in F (G5). Done 2026-11-10 (exit 0; `JOURNAL.md`; the job as built used row swaps and PCA directions with a matched
   control, no trained rotation, and ran the between-model swaps of step 2 in the same job). Outcome: at the operand's rows the
   variable is the word's identity and no subspace of up to 32 directions moves it; by the middle of the body it is a state at each
   candidate word's own row (clearing it stops the edit, 8 of 8 in S + P0 and O + P0; setting it on a second word deletes both, 6 of
   8 in F); F's rows work in S + P0 and in O + P0 at the host's own rates with no map. The plan as written: DAS with a rotation of small dimension finds the subspace at rows before the edit that holds which word to
   edit; its value is swapped between two items of the same task. Controls: a randomly initialized copy of F under the same procedure
   (DAS reads 0.64 on random networks), a random subspace of equal size. About ten GPU-minutes (assumed). Conventional version:
   labelling units by their top-activating text. Doing it: no. Intention: the "which word" variable, readable and settable, in a byte
   model. Surprise: no subspace moves the edit; then the pointer is spread over rows and a connector must read rows, not a direction.
2. **`swap_1`**: the same variable swapped between models, up a ladder with a built-in known answer: S and O share a body (equal by
   hash, `results/smoke_ids_1/`), so a swap at body rows must work; then F into S carrying P0 (two solutions to one task); then F into
   O; a small map per pair, step 1's controls; tens of GPU-minutes (assumed). Conventional version: none (Model Alignment Search is shown
   only on small networks). Intention: the first swap of a procedure's variable between two real language models with different
   interfaces. If F's pointer drives S + P0's edit through a small map, the two solutions share the variable; if not, they solve the
   task differently and a connector must be built per host.
   Run inside `pointer_1` (parts 3 and 4) with no map: the swap works at the host's own rates from F into S + P0 and into O + P0;
   S + P0 into F had 8 pairs, too few. A map was not needed, so none was fitted.
3. **`letters_1`** (G1). Done 2026-11-10 (exit 1 at the own-byte control, every result saved; `JOURNAL.md`): the middle letters read at
   their own byte and near the most-frequent-letter level after pooling, in S, F and O; F's encoder carries the first letter (0.68 against S's
   0.17), not the middle; the surprise did not happen. The plan as run: scored per position, positions 3 to n−2 of words of 6 or more letters deciding; lemma-disjoint
   split; an MLP probe beside ridge; a random-embedding control; known answers first (first letter from O's layer 0 far above that
   control; the letter at byte k from the encoder state at byte k near 100%). About ten GPU-minutes.
   Conventional version: a probing study over many targets, layers and seeds. Doing it: no; one probe set. Intention: the first
   comparison of a byte encoder's per-byte states with its body's rows. Surprise: middle letters readable everywhere in the body; then
   the tasks lack computation, not letters, and connectors carry the host's variables.
4. **One connector found by local tests** for one letter position on one task, with every control listed under the comparisons.
   Conventional version: a trained cross-attention layer (CALM), which is the comparison, not the step. Intention: the first measured
   connection, found locally, that carries a fact from one network's site into another's and changes an answer, against all its
   controls; a null at any strength says the sink site is wrong, and the next step is the demand map.
   Built 2026-11-10 as `rand_1` (is the target ability missing on random strings in S, S + P0, F and O) and `connector_1` (a letter
   read from the encoder's per-byte state by a ridge probe, written as a class-mean direction at the deciding row), commit
   `17f205c2f` on `research/bytegraft-conn`, `NOTES_connector.md`; reviewed (`review_2026-11-10_connector.md`). `rand_1` ran after
   its fixes (`JOURNAL.md`): F spells random strings as well as real words (89 and 83), S spells a letter inside a patch about half
   as often as one that ends a patch, and the ability missing everywhere is an edit at a named letter (F deletes a named letter that
   is not the last in 0.19 of real words, 0.40 of random strings; a final letter cannot be scored from `rand_1`'s rows, because a
   copy of the word cut at len(gold) bytes equals the gold) [corrected 2026-11-11, AUDIT §8.19]. `connector_1` was changed after the review (`69ab1b1c5`: strength
   in units of the row's norm, a full row swap as the test at full strength, a hard-read condition, frozen verdict rules, known
   answers on GPU, cells split by whether the source letter ends a patch; the deciding cell is the letters inside a patch) and waits
   for the reviewer's second read. Run 2026-11-10 after two reviews (`2016c1aec`; `JOURNAL.md`): on S + P0 the connector raises the
   right letter's top share on inside-patch letters from 0.77 to 0.95 (real words) and spelling of 25 held-out real words from 6 to
   14, free running, with every teacher-forced control as it should be; the free-running counts were decoded with no random
   direction and no shuffled map [corrected 2026-11-11, AUDIT §8.4]; F has no room; the row swap is followed on 0.72 to 0.92, so the body's last
   row sets the letter. Owed before any claim: the in-host comparison at equal numbers.
   Two parts, tested apart (Tigges et al.): a host reads a shared write direction through a product, the reader's up input taking the
   signal and its gate taking context neurons. A connector likewise has the value it carries and the condition that opens it. The
   condition is read from the host (the variable `pointer_1` looks for); its control is the same connector always open.
5. **`tails_1`** (ways 7 and 8; added 2026-11-10). Run 2026-11-10 as `tails_2` (`JOURNAL.md`): no count exists for F, whose MLP
   writes carried into S give −0.04 of its advantage while its attention outputs alone give 0.81 (P0: 0.32 and 0.77, both 1.00;
   F's attention outputs are computed on a stream that holds F's earlier MLP writes) [corrected 2026-11-11, AUDIT §8.5];
   256 attribution-ranked events give 1.12, a set built by the ranking, not a property of F; the strongest 8% of activations do not
   keep these models' picks (changed on 29 to 73% of items). Way 8's unit is therefore the attention write (step 10). The plan as
   written follows. Host S, donors F and S + P0, on dev items F answers and S does not, read at S's
   first wrong byte (folded gold log-odds, fp32). Part A, known answers: F's events into F change nothing; all events together equal a
   direct swap of the MLP outputs. Part B, once: keep the strongest 8% of each layer's 8,192 neuron activations per row and zero the
   rest, in S, F and O, against a random 8% and against all but the strongest 8%, with the RMSNorm after the MLP left free and held.
   Part C: rank every event (layer, row, neuron) by one backward pass on the host (gradient times the donor-minus-host write) and add
   the top M to the host with the donor's values, M from 1 to all; controls: M random events; ranking by the size of the difference.
   Conventional version: repeat the paper's sparsity table on our models. Doing it: part B only, once, because we use the paper's unit
   on dense models with the norm after the MLP, which the paper did not test. Intention: the number of neuron events that must cross
   from a donor to a host for the host to gain a skill, and whether F and the LoRA patch cross at the same neurons; the paper shows
   that one model is sparse, not that the difference between two is. Surprise: a few hundred distinct neurons carry most of F's
   advantage; then agents describe those units with the paper's four tests and the same set is tried from F into O. If it takes
   thousands, the crossing unit is a direction, connectors stay directions, and neurons are for reading only. Published near this:
   single SwiGLU neurons copied between checkpoints of one lineage (Sun et al. 2604.13694); a fine-tune's activations patched into its
   base by component (CMAP, Prakash et al. 2402.14811, `research_pass_2026-11-10b.md`). A count of crossing events was not found in
   either; no search under the field's terms has been run for it yet, so no claim.
7. **`connector_2`** (added 2026-11-10 after `rand_1`; built only if `connector_1` shows a write that works). The same read and
   write used where the ability is missing: while F, and S + P0, copy a real word under del_char, the identity of the next letter
   (read from the encoder's state at that letter's byte) is written at the deciding row. Readout: free-running accuracy on targets
   that are not the last letter, against the wrong-letter and random-direction writes. Conventional version: fine-tune on character
   edits. Doing it: no. Intention: a joined system that edits at a named letter where its host does not, with a reference from the
   host itself: 0.19 on real words against 0.40 on random strings in F (`rand_1`). Surprise: real words rise to the random-string
   level; then the host has the circuit and lacked only the letters. If nothing moves while `connector_1`'s write works on spell,
   the host lacks the comparison and the next connector supplies the match, opened by the address of `pointer_2`.
8. **`bench_1`, the instrument server** (added 2026-11-10; the workflow's slowest part). One instance kept warm during a working
   session, S, S + P0, F and O loaded once, serving a small set of reviewed operations: decode with stored-row comparison; the
   teacher-forced readout at a deciding byte; read a row or a neuron's activation at (layer, row); write, swap or set a coordinate
   at (layer, row); add neuron events. Each operation is today's reviewed code moved behind one interface, with its known answer run
   at start (own rows written back; stored decodes reproduced byte for byte). A question is then a short script of these operations,
   reviewed as a script, with its fit and test halves and its rule written first. Conventional version: none; this is how the
   Goodfire harness is built (an activation server, `LIT_surgery.md` §4a). Intention: the time from a question to its answer falls
   from about 90 minutes to about 10, and several agents can ask questions of one GPU; that is the form the many-agent work needs.
   What would show it failed: a question that still needs a new job file, or a result that a full job does not reproduce. Cost: one
   build and review cycle, then one instance-hour per hour while warm, under the lease that ends it when idle.
9. **`connector_O`** (added 2026-11-10 after `connector_1`; the first join of two networks, S's encoder and O, whose body tensors
   equal S's [corrected 2026-11-11, AUDIT §8.7]). Run 2026-11-10 (`JOURNAL.md`): it works
   on O and on O + P0 (free running, real words 11 → 15 and 6 → 14 of 25; random strings 14 → 19 and 2 → 16), the token model's last
   row sets the letter on 1.00 of swaps, and the byte model's directions work unchanged (0.87 to 0.99 of the host's own; expected,
   since O's body tensors equal S's, `O_load.body_equals_S`) [corrected 2026-11-11, AUDIT §8.7]. A write at
   layer 11 does a fifth as much. The plan as written follows. Host O + P0, the token model, which has
   no byte encoder; donor, S's encoder running beside it on the same text. The same read (ridge from the encoder's per-byte state)
   and the same write (a class direction at the last layer's deciding row, here the token before the letter), teacher-forced and
   free running, with `connector_1`'s conditions, frozen rules and known answers. Two sets of directions: the host's own class means,
   and S + P0's class means used with no map (the two share a body; `pointer_1` found their rows interchangeable). Conventional
   version: train cross-attention from the encoder into the token model (CALM), or spell the word out in the prompt; both are the
   comparisons, run after. Doing it: no. Intention: a token model that spells from another network's letters through 26 directions,
   found without training the joined system. Surprise: S + P0's directions work in O + P0 unchanged; then a connector built in one
   model of this lineage is a connector for all of them (the two share body tensors, so this is expected, not a surprise)
   [corrected 2026-11-11, AUDIT §8.7]. If the host's own directions fail, the token model's last row is not where
   its next letter is set, and the swap in the same job says so.
13. **After `join_2`** (added 2026-11-11). (a) The emergent cell: does F's body hold the answer to contains_char that F does not
   give? One bench question: F's last-prompt row at each point written into O's row, and the same within F read through O's last
   layers; conventional version: a probe on F's rows; done only as the known answer beside the swap. Intention: a computation a
   donor has and does not express, freed by a host; surprise: the answer is in F's rows by the middle of the body and is lost in
   its last layers. (b) The letter gap: F's rows for the source word written into O at the body's input and early points, for
   spell, spell_inverse and contains_word; intention: the second bundle the join needs to reach its donor. (c) `olora_2` read
   against the join. (d) Then the assembled system with the parts that pass.
   Done 2026-11-11 (`JOURNAL.md`): (a) the answer is in F's rows at point 13 taken together (0.76 through O's last layers, 0.46
   through F's own), not in its last row (0.76 is the test half; on the fit half 0.68 against O's 0.58; no no-skill control for
   this write) [corrected 2026-11-11, AUDIT §8.21]; (b) F's early rows over the source word do not close the letter gap; (c) the LoRA
   trained on O reads 0.444 where the join reads 0.390 (word tasks 0.545 against 0.595): one size, different routes (by the strict
   rule the LoRA's lead is about +0.033; the per-task pattern changes with the rate, only the means are stable)
   [corrected 2026-11-11, AUDIT §8.17, §8.18].
14. **An independent read before anything is called a result** (added 2026-11-11). A different model recomputes the headline
   numbers of `heads_1`, `join_1`, `join_2`, `olora_2` and the bench questions from their stored decodes and rows, tests whether
   each known answer and control could have failed, and opens the saved samples. Conventional version: this is it, and it is done
   once because the project's rule is that a result is closed only after it.
15. **`join_3`** (added 2026-11-11 after the audit, `AUDIT_2026-11-11.md`; `JOURNAL.md`, last entry). The fresh-items join again,
   with strict scoring and two controls. Conventional version: rerun with the correct scorer and a matched control. Doing it: yes,
   once, because the audit found the control unmatched and the scorer loose. Intention: the join's number under strict scoring,
   with a no-skill donor matched to F on the size of the change, and F's writes from another item as the content control.
   Surprise: the size-matched no-skill donor also raises the host; then the gain is not the donor's skill.
   Done 2026-11-11 (`JOURNAL.md`; `results/bytegraft/join/join_3/out/metrics.json`): strict scoring on 480 of `join_2`'s items, O
   alone 0.227, joined 0.456 over the 12 tasks (word tasks 0.175, 0.630; `steps.summary.means`). The no-skill donor matched to F's
   landed size on every layer-step, the size being summed over all carried rows, so that the deciding rows, which hold under 1%
   of it and carry the gain, were not matched [corrected 2026-11-11, AUDIT b §8.1]
   (`steps.results.scoring.landed.S_scaled`) reads 0.190, 16 items fixed and 34 broken against O
   alone: the surprise did not happen. F's writes from another item read 0.031, and the text follows that other item on 397 of 480
   (`results/join_3/other_follows.json` `follow_total`): the joined text is the donor's content.
16. **`join_4`** (added 2026-11-11 after `join_3`). Conventional version: activation patching by position and by layer, to localize
   where an effect enters. Doing it: yes, once, as a fork between two readings with different next steps. Intention: carry F's
   writes only at the context rows (every matched row before the last prompt row) or only at the deciding rows (the last prompt row
   and every generated row), and for the deciding rows only at layers 12 to 15 or only at layers 0 to 11, on `join_3`'s 480 items
   with strict scoring. If the context rows alone give at least two thirds of the gain, the host's own deciding rows compute the
   answer from the donor's writes on the prompt, and agents can look for the named variables there; this would surprise the
   coordinator. If the deciding rows alone give it, and the last four layers suffice, the join is F's answer read through O's
   unembedding, and the wholesale join at 1B is not built on further: the next pair must be one where the host has to contribute
   (the ladder's step 2). If the deciding rows need layers 0 to 11, O's MLPs compute on F's states and the next question is what
   they add.
   Fixed before the launch (review `review_2026-11-11_join4.md`, no W finding, C1 and C2; job at `425fde913`): where the two
   parses do not both close a patch at the last prompt row, that row is not carried at the first step, so there `context` equals
   `all` and `deciding` equals O alone for the first answer token; this raises share(context) and lowers share(deciding) against a
   join that could carry the row. So both shares are read twice, on all 480 items and on the items whose last prompt row is carried
   at the first step (the stored per-item flag), by the same 2/3 rule; if the two disagree, the subset decides and the entry says
   so. After the run, from the stored outputs: the carried-row share of `context` plus that of `deciding` must equal `all`'s, or
   no reading is made.
   Done 2026-11-11 (`JOURNAL.md`; `results/bytegraft/join/join_4/out/metrics.json` `steps.summary.strict_readings`, the same point
   shares in `results/join_4/subset_shares.json`): the deciding rows alone give 0.93 of the gain over the 12 tasks and 0.99 on the
   word tasks, the context rows alone 0.15 and 0.15; the surprise did not happen. At the deciding rows the last four layers alone
   give 0.66 (12 tasks, printed "need both layer ranges") and 0.71 (word tasks, "the last four layers suffice"), both intervals
   across the 2/3 line; layers 0 to 11 alone 0.34 and 0.41. Both checks passed: the first-step row sets add up on every item
   (`first_step_partition_worst_gap` 1e-16), and the last prompt row is carried at the first step on all 480 items, so the subset
   reading is the full one. Next: step 17.
17. **`pair_1`** (added 2026-11-11 after `join_4`, research pass 7 and `FEASIBILITY_pair2_2026-11-11.md`; being built in
   `research/bytegraft-tails`). Conventional version: score both parents and the merged system on a benchmark where each parent
   leads, as model-merging papers do. Doing it: yes, once, in that form. The byte model's paper (Table 2, read in
   `FEASIBILITY_pair2_2026-11-11.md` §1) has the token model ahead on Jeopardy (76.4 against 69.6), DROP (52.7 against 43.1) and
   NaturalQs (46.8 against 40.9) and the byte model ahead on CUTE (60.0 against 27.5), so this pair can show "above both parents"
   or fail to; the 7B pair does not fit one L40S with the host in fp32 (§3 of that file). Intention: 240 fresh CUTE items and 320
   Jeopardy items; O alone, F alone, the all-heads join, the no-skill join, and row or layer subsets chosen after `join_4`; readings
   G1 to G4 as in the feasibility file §5. Surprise: the all-heads join keeps the host's lead on the questions (after `join_3` and
   `join_4` the coordinator expects it to fall to F's level). If it falls, the problem handed to many agents is a selective join:
   carry what gives CUTE without what costs the questions, scored against a scripted ranking, against a black-box search at an
   equal number of evaluations, and against choosing one model per item. If it keeps the lead, the next run measures the two-set
   margin at a size that resolves it (DROP).
   Done 2026-11-11 (`JOURNAL.md`, last entry; `results/bytegraft/pair/pair_1/out/metrics.json` `steps.results.pair`; 400 questions,
   not 320; joins `all` and `S` only, no subsets). Questions, normalized exact match (`questions.accuracy`): O 0.4575, F 0.3825,
   joined 0.4275, the S join 0.400; G1 printed, neither G2 sentence, G3 with "(control moved)" (S − O −0.0575 on the questions;
   `readings`). CUTE, strict, fresh items (`steps.results.accuracy.all`): O 0.183, joined 0.350, F 0.5375. Two-set mean 0.389 for
   the join against F's 0.460 and 0.4975 for the better parent per set (`two_set_mean`, `better_parent_two_set_mean`): not above
   both parents. The join sits between the parents on the questions; where they differ its answer is O's on 82 items and F's on 33
   (`results/pair_1/readouts.json`). contains_char on 20 fresh words of 4 or more letters: 10 of 20, which corrects `join_2` to
   `join_4`. Next: step 18.
18. **`q_token_rows`** (added 2026-11-11 after `pair_1`; a bench question on the instrument server, step 8). Conventional version:
   stitch the better model's hidden states into the weaker model at a layer where the two were trained to agree (model
   stitching), and score both task sets. Doing it: yes, as a bench question, in GPU-minutes. `pair_1` shows that the character
   skill needs F's shell and that the question lead is O's. The byte model's first stage trained its encoder so that the body's
   states after the first layers match O's on the same text (Bolmo §3.2.1, as "The principle" above records), so O's rows can be
   written into F at matched rows with no map. Intention: F as host, with O's residual rows written at the prompt's rows at an early
   point, scored on the questions (does F rise toward O's 0.4575 from 0.3825) and on CUTE (does F keep its 0.54): a single joined
   system above both parents on the two-set mean, which nobody has shown for a byte model reading through a token model's rows.
   Surprise: the questions rise to O's level and CUTE stays (the coordinator puts this near one in three: stage 2 moved F's body,
   and rows where the two parses differ cannot be matched). If both hold: composite items (a question whose answer must be spelled
   or edited), where choosing one model per item cannot win. If the questions do not rise: the next arm swaps MLP outputs. The
   questions did not rise. F reads O's states at body layer 3 on the prompt rows (the derangement makes it answer the donor
   question), yet with them in place of its own it keeps its own answer on 205 of 300 and takes O's on 19 of the 166 items where
   the two differ. So O's lead is not in those states; the bound allows a gain up to +0.023, and F's later layers are untested
   [corrected 2026-11-11, AUDIT b §8.10]. If CUTE falls: which rows must stay F's is the search problem for many agents.
   Done 2026-11-11 (`JOURNAL.md`, last entry; `results/bench_q3/q_token_rows.json` `readings`; session `bench_3`): point 3 chosen on
   100 fit questions; on 300 test questions F with O's rows 0.390 against F alone 0.400 (−0.010, −0.043 to 0.023), O's rows from
   another question 0.040, S's rows 0.360; CUTE 0.5375 to 0.333 (−0.204), the word tasks most (ins_word 15 to 3 of 20). Printed:
   "CUTE falls" only. The surprise did not happen: the questions do not rise and CUTE falls. Next: step 19.
19. **`dist_1`** (added 2026-11-11 after `q_token_rows` and "State of the evidence, 2026-11-11" above). Conventional version:
   compare the two networks' representations across checkpoints (CKA), or stitch them with a trained layer. Doing it: not the
   similarity score; the direct measure, once: the same no-map join with the host replaced by earlier public training checkpoints
   of the token model, because the standing objection to every join result here is that this pair was built to be patchable
   (research pass 7, `research_pass_2026-11-11a.md` §8 item 1). Intention: the join's gain on the word tasks as a function of how
   far the host is from the donor's base, in training steps, with the no-skill join and the host alone at each distance; nobody
   has measured how far a no-map join of attention writes reaches (not yet searched under the field's terms). Surprise: the gain
   holds for a host at half of training. If it holds: joins need far less shared history than assumed, and the next host is an
   unrelated network with a small map. If it falls quickly: the map between two bodies is the missing connection, and the next
   step compares a closed-form map fitted on a few hundred prompts with connections found by agents, on the nearest host where the
   no-map join fails. First, before any build: which checkpoints of `allenai/OLMo-2-0425-1B` are public (verify on the hub; never
   assume a revision name).
   Done 2026-11-11 (`JOURNAL.md`; `results/bytegraft/join/dist_1/out/metrics.json` `steps.summary.dist`; hub facts in
   `NOTES_join.md`): hosts `main`, stage 1's end (`stage1-step1907359-tokens4001B`, 0.988 of `main`'s steps, by the model card's
   account; `main` is not byte-equal to any public branch) [corrected 2026-11-11, AUDIT c §8.3] [by its weights H is not on `main`'s
   run as stored: every weight matrix has a cosine within ±0.002 with `main`'s, and no linear map relates the two models' embeddings
   (`diff_1`; AUDIT d §4); the step share is the branch name's] [corrected 2026-11-11, AUDIT d §8.4], 50% and 10%, on
   `join_3`'s 200 word-task items. On `main` the join reproduces `join_3` (0.175 alone, 0.630 joined to F, 0.185 joined to S). At
   every earlier host both joins read 0.000 and write unrelated text (`results/dist_1/recompute.json`), while the host alone reads
   0.170, 0.140, 0.115 and passes its own-heads and empty-set known answers; relative weight distance from `main` 1.106, 1.325, 1.431
   (`distance`). The gain falls at once, the branch this step sends to a map between the two bodies. `srows_1` ran beside it from
   the same commit ("State of the evidence", (a)). Next: step 20.
20. **`map_1`** (added 2026-11-11 after `dist_1`; being built). Conventional version: model stitching, a linear map per layer fitted
   by least squares between the two networks' activations on the same text. Doing it: yes, in the field's own form, once: `dist_1`
   shows that the map is the missing connection, and the closed-form fit on text that holds no editing item is the strongest
   conventional comparison; it must be run before any map built another way. Intention: F's editing skill carried into the
   stage-1-end host through a per-layer linear map from `main`'s attention outputs to the host's, fitted in closed form on a few
   hundred question prompts (no editing item). Controls: the no-skill donor through the same map; a map fitted on mismatched pairs;
   `main` itself as the donor through the map (the map's fidelity). Nobody has shown a byte model's skill joined into a token model
   across such a map at every decoding step (nearest found: 2608.27115 patches residuals between two models through a Procrustes
   rotation, research pass 7; not searched for this form). Surprise: the map restores the join fully (word tasks at 0.5 or more).
   If it does: the reach of a join is set by a cheap linear fit, and the "built to be patchable" objection is answered; what agents
   could add must then be something a closed-form fit cannot do, and none is known yet. If it does not: the mismatch is not linear
   at the attention outputs, and where it breaks (which layers, which rows) is the next question. Then the map's cost (prompts
   needed) against distance at the 50% and 10% hosts: G4's curve.
   Run 2026-11-11 (`JOURNAL.md`; `results/bytegraft/join/map_1/out/metrics.json` `steps.summary`, `steps.results.map`;
   `results/map_1/recompute.json`): host stage 1's end; per-layer ridge maps fitted on 300 question prompts, and a second set on
   those plus 300 dev prompts in the task format, applied in the replace form at every matched row and all 16 layers, on `join_3`'s
   200 word-task items. The host alone reads 0.170. F through the question-fitted maps 0.000, as through the shuffled map; S
   through them 0.120; `main`'s own writes through them 0.105, with the text changed on 194 of 200 items. Through the task-format
   maps F 0.045 against S's 0.110 by the strict rule, 0.115 against 0.110 by the lenient one; on contains_word both answer Yes to
   every item. Printed: "not readable: the map does not pass F's skill directions (layers 8, 9, 12, 13, 14)"; "it does not" for
   the task-format maps; "the shuffled map gives nothing". The surprise did not happen, and the map's own fidelity control fails:
   S, whose writes on `main` change 26 of 200 texts, changes 192 of 200 through the question-fitted maps (165 through the
   task-format maps) on the matched rows. After the host's norm, at the first step and averaged over layers, the mapped writes of S
   and `main` differ from the host's own write by 1.00 times its size through the question-fitted maps and 0.42 through the
   task-format maps, against 0.60 for F's whole correction on `main`. The relative errors before the norm are 0.56 and 0.21; the
   0.21 is largely in-sample, because each word task's few-shot lines are in the task-format fit text
   (`results/audit_2026-11-11c/audit_map1.json` `fidelity_after_norm`, `texts_differ_from_alone`;
   `results/audit_2026-11-11c/audit_dist1.json` `hosts.main.texts_differ_from_alone`) [corrected 2026-11-11, AUDIT c §8.10]. Next:
   step 21.
21. **`diff_1`** (added 2026-11-11 after `map_1`; written before its launch). The skill part alone, added to the host's own writes
   at the deciding rows, through maps anchored on activations and on the vocabulary.
   Conventional version: fit a better stitching map (more text, a map on the residual stream, a trained linear layer) and replace
   the host's writes again. Doing it: not yet. `map_1` shows the replace form fails on fidelity before the skill is in question
   (`main`'s own writes through the map read 0.105 against the host's 0.170 and change 194 of 200 texts), so the next cheap
   question is the form of the connection, not the fit. The trained linear layer is run once, as the existence check and as
   comparison 4, if every closed-form map fails.
   What runs: host H (stage 1's end). At the deciding rows only, after the host's own `post_attention_layernorm`, the host's
   landed write gets + T(n(F's write) − n(S's write)), where n is S's post-attention norm (equal to `main`'s): the skill part of
   what the working join lands in `main`. The host's own writes stay; a donor without the skill adds exactly zero. Maps T from
   `main`'s residual coordinates to H's, applied without bias: (act) a per-layer ridge fit on landed attention writes, task-format
   fit text; (E) least squares between the two token-embedding matrices; (U) the map that makes H's unembedding (with the final
   norm's gain) read T d as `main`'s reads d; (U late) the same at layers 12 to 15 only; (Upts) the published form: least squares
   that maps `main`'s unembedding rows, taken as points, onto H's (Emb2Emb, Lee et al., arXiv 2503.21073 §6, which moves a fixed
   steering vector between models this way). If the two residual bases are related by x_H = M x_main, (E) and (U) estimate M and
   (Upts) estimates M⁻ᵀ; they agree when M is orthogonal. E, U and Upts use the two weight files only, no forward pass. Control
   per map: a random direction of the same norm at every row, layer and step (100 items). The comparison in the field's form,
   `wdiff`: the host alone with W_host + (W_F − W_S) in every body tensor, no donor running (fine-tuning transfer, Lin et al.,
   arXiv 2503.20110); on `main` this arm is phase 1's "F's body in O" (`o_transfer_1`). Known answers: on `main` with the whole
   landed change the post-norm hook reproduces `srows_1`'s stored `deciding` texts; with S as both donors the texts equal the host
   alone; H alone reproduces `map_1`'s stored texts; each map fitted from `main` to `main` is the identity. Reference R: the
   difference form's gain on `main` with T = identity, on 100 items.
   Intention: a donor's procedure carried at every decoding step into a host that shares no coordinates with it, by adding only
   the difference a fine-tune made, through a map built from two weight files with no forward pass and no training. Published: a
   fixed steering vector moved between models by a least-squares map between unembedding matrices (2503.21073) or by trained
   autoencoders (2503.04429, abstract only read); a fine-tune's weight difference added to another checkpoint, which their own
   controlled test on OLMo 2 7B finds does not help a stage 1 checkpoint when it comes from a stage 2 checkpoint (2503.20110 §4.2).
   Not found in a first search (three queries, to be widened by research pass 8 before any claim): a donor running beside the
   host with its per-step activation difference added through such a map. Surprise: a vocabulary map carries half or more of the
   skill part. Then: the 50% and 10% hosts (G4's curve), and a host of another lineage that shares only the tokenizer (ladder step
   3). If only (act) carries: the same hosts with (act). If none carries while R holds: the skill part is not carried by a linear
   map from these anchors; next the trained linear layer once, and the first connector search by agents against H's own readers
   with black-box search at an equal number of evaluations beside it.
   As first written (replaced by the amendment below; kept for the record), the rule: "Rule (frozen before launch): the 200 word
   items, strict rule, the lenient read printed beside. If R is below half of 0.445: "not readable: the difference form does not
   carry the skill on `main`". Else per map: "carries" when (map − H alone) has its interval above 0 and is at least R/2; "does
   not" when it is below R/4 or its interval holds 0; else "partly". A map's sentence counts only if its random-direction
   control's interval holds 0 or lies below it. `wdiff`: "the weight difference carries the skill into H" when (wdiff at H − H
   alone) has its interval above 0 and is at least half of (wdiff at `main` − `main` alone on the 100-item subset); "it does not"
   when below a quarter of it or the interval holds 0; else "partly"; "not readable" when (wdiff at `main` − `main` alone) is below
   0.10 or its interval holds 0. Five maps are read, so a single "partly" is exploratory until read on fresh items. Cost: about 60
   GPU-minutes on one g6e.2xlarge."
   Amended 2026-11-11 before launch, after AUDIT c §6 and the pre-launch review (`review_2026-11-11_diff1.md`, copied from the tails
   branch: no W finding; C1, the four random controls shared one direction; C2, no job-level check could catch a wrong map
   orientation; both fixed at `b5c1a06df`). The run has not launched. What follows is what the run prints.
   What changes in what runs:
   - A no-map baseline at H, `dF_idH`: the difference form with T = identity. Each map is read against it as well as against H
     alone (AUDIT c §6.1).
   - The control per map is the same map applied to F − S taken from another item of the same task (`join_3`'s other-item
     pairing), on the 100-item subset, in place of the random direction (CLAUDE.md, Instruments 3: a structured control from the
     same operator, matched on energy; AUDIT c §6.2). The random-direction controls are built and are not in this launch.
   - A positive control per map on the real models, no decoding (AUDIT c §6.3): at the first step's deciding row, for consecutive
     item pairs within a task, the cosine between T applied to `main`'s own difference of landed writes and H's own difference, per
     layer; `transport_cosine` is its mean over the layers the map is applied at. The identity map's value is printed as the floor.
   - R, and `wdiff` at `main`, are read on the same 200 items as the maps (AUDIT c §6.4).
   - For G4 (AUDIT c §6.9): per-tensor norms and cosines between `main` and H, and the per-layer landed-over-own value of S's write
     on H.
   Rule (frozen before launch; replaces the first one). The deciding quantity is the four edit tasks (del_word, ins_word, sub_word,
   swap_word; 160 items), strict rule, mean of the four task means. contains_word is printed apart with its Yes and No counts and
   enters no sentence: H alone answers Yes on 34 of 40 (`results/map_1/recompute.json` `contains_word.O`), and `map_1`'s strict
   difference was decided there by a missing closing quote (AUDIT c §6.5). R = (`dF_id` − `main` alone) on the edit tasks. If R <
   0.25, half of `main`'s edit-task skill part in `dist_1` (joined to F right on 96 of 160 edit items, joined to S on 16; per task
   the two differ by 22, 23, 20 and 15 of 40, so the mean of the task means is 0.50; `results/audit_2026-11-11c/audit_dist1.json`
   `hosts.main.accuracy.strict`): "not readable: the difference form does not carry the skill on main". Else per map, and for the
   no-map baseline by the same rule: "carries" when (map − H alone) has its interval above 0 and its mean is at least R/2; "does
   not" when its mean is below R/4 or its interval holds 0; else "partly". A "does not" prints as "not readable: this map does not
   carry main's own differences into H's" when the map's `transport_cosine` is below 0.5. The threshold 0.5 is chosen, not
   measured: a midpoint between the identity map's floor and 1, which is 0.5 only if that floor is near 0; the floor is printed
   beside it, and the threshold is not moved after the floor is seen. A "carries" or "partly" is followed by "above no map" when
   (map − `dF_idH`) has its interval above 0, else "not above no map: the gain is not the map's"; and by "follows the item" when
   (map − its other-item control) on the subset's edit tasks has its interval above 0, else "does not follow the item: the reading
   does not count as skill". If the same rule on the lenient numbers gives a different sentence: "the scoring rules disagree:
   exploratory". `wdiff`: its four branches as first written, on the edit tasks, with its reference (wdiff at `main` − `main`
   alone) read on the 200 items. Five maps and the baseline are read at once, so any single "carries" or "partly" is exploratory
   until read once on fresh items, named now (AUDIT c §6.6): `pair_1`'s fresh items of the four edit tasks, 20 per task, 80 in
   all, the ids `published:<task>:<n>` for del_word, ins_word, sub_word and swap_word in
   `results/bytegraft/pair/pair_1/out/metrics.json` `steps.items.ids`, drawn from `bank/smoke_7/season_1/published.jsonl` in
   `published_sample`'s seeded order under its dev rule, none of `join_2`'s 600 and so none of the 200 items read here
   (`JOURNAL.md`, the `pair_1` entry, "Items"; `NOTES_join.md` on the tails branch, "pair_1", "Phase 2 (`--sample pair`)"); `pair_1` decoded them on
   `main` only (O, F, the F join and the S join; `out/decodes.jsonl`), never with H. Cost: about 60 to 70 GPU-minutes on one
   g6e.2xlarge.
   Run 2026-11-11 (`JOURNAL.md`; `results/bytegraft/join/diff_1/out/metrics.json` `steps.summary`, `steps.results.diff`;
   `results/diff_1/recompute.json`, which reads the weight-difference rows by file order, since they carry the label `O`, and H alone
   from `map_1`'s rows): all 18 known answers passed. By the frozen rule every map and the no-map baseline print "not readable: the
   difference form does not carry the skill on main": R = −0.025 (−0.094 to +0.0375) strict, below 0.25; by the lenient rule +0.225
   (0.144 to 0.306), also below it (on `main` the difference form with no map ends the text before the closing quote on 93 of 200
   items). `wdiff`: "it does not" (Rw +0.200; `wdiff` at H 0.000). Exploratory, on the edit tasks at H: H alone 0.075; no map 0.044;
   `act` 0.094; `E` 0.119; `U` 0.281 (+0.206, 0.150 to 0.263, 33 fixed, 0 broken; above no map and above its other-item control by
   +0.2375 each); `U` at layers 12 to 15 0.269; `Upts` 0.000; `wdiff` 0.000. Every `transport_cosine` is below 0.5 (identity 0.001,
   `U` 0.096). Next: step 22.
22. **`diff_2`** (added 2026-11-11 after `diff_1`; written before its launch). Is `diff_1`'s gain a join inside the host or an
   addition to its logits, does it hold on fresh items, and how far does it reach.
   Conventional version: proxy tuning (2401.08565): the host's logits plus an expert's minus an anti-expert's, at each step. Doing it:
   yes, once, in two forms on the same items, because it is the strongest conventional account of `diff_1`'s gain and must be run
   before any claim: (P1) the logit form of the same quantity: Σ over layers of `main`'s unembedding read of d (through the final
   norm's gain), added to H's logits at the deciding rows, with no write into H's body; (P2) proxy tuning on body outputs: `main`'s
   final norm and unembedding applied to F's and to S's last body state at the deciding row, their difference added to H's logits.
   What runs. Run A, host H: (a) the frozen fresh read: `pair_1`'s fresh items of the five word tasks (80 edit items decide, 20
   contains_word items printed apart; `results/bytegraft/pair/pair_1/out/metrics.json` `steps.items.ids`): H alone, `dF_U`,
   `dF_U_late`, `dF_idH`, and `dF_U_other` with pairs drawn inside the fresh set by `join_3`'s pairing rule; (b) on `diff_1`'s 200
   items: P1, P2, `dF_U` at layers 0 to 11 only, `dF_U` at layer 15 only. Run B, distance and the owed comparisons: `dF_U` with its
   other-item control at the 50% and 10% hosts (each host alone as its reference; `dist_1`'s stored texts as known answers); at H the
   rotation maps that Ariadne (2610.32581) and RISE report beat ridge: orthogonal Procrustes on landed attention writes (task-format
   fit text) and on the token-embedding rows.
   Intention: either a donor's procedure carried into a host's body through a map built from two weight files, or the same gain from
   logits alone, which would say the host's body takes no part and the result is proxy tuning across a byte/token interface through a
   shared unembedding. Surprise: `dF_U` at layers 0 to 11 alone carries a clear part of the gain while P1 does not reach `dF_U`; then
   the host's own late layers use the signal, and the next step is where (which layers read it). If P1 or P2 matches `dF_U`: the join
   is a logit addition; say so plainly; what remains new is narrow (the expert is a byte model read through a token model's
   unembedding), and the plan returns to joins that need the host's body (the internal join works on `main` only). If the fresh read
   fails: `diff_1`'s gain does not hold; stop building on it. Distance: if `dF_U` holds at the 50% and 10% hosts as at H, the reach of
   this form is set by the vocabulary, not by the host's coordinates (as a logit addition would predict). [by its weights H is not
   on `main`'s run as stored: every weight matrix has a cosine within ±0.002 with `main`'s, and no linear map relates the two
   models' embeddings (`diff_1`; AUDIT d §4); the step share is the branch name's] [corrected 2026-11-11, AUDIT d §8.4].
   Rules (frozen before launch), all on the edit tasks, strict rule, lenient printed, paired intervals: (i) fresh read: "holds" when
   (`dF_U` − H alone) on the 80 fresh edit items has its interval above 0 and its mean is at least 0.103 (half of `diff_1`'s +0.206),
   and (`dF_U` − `dF_U_other`) has its interval above 0; "does not hold" when the first interval holds 0 or the mean is below 0.052;
   else "partly". (ii) logit account: "a logit addition accounts for it" when (`dF_U` − P1) or (`dF_U` − P2) has an interval that
   holds 0 or lies below 0; "the body takes part" when both intervals are above 0 and (`dF_U` at layers 0 to 11 − H alone) has its
   interval above 0; else "undecided". (iii) distance, per host: "reaches" when (`dF_U` − host alone) has its interval above 0 and is
   at least half of H's value in this run or `diff_1`'s +0.206 and (`dF_U` − other-item) is above 0; "does not" when the interval
   holds 0; else "partly". (iv) each rotation map by `diff_1`'s amended rule with reference +0.206 in place of R. Known answers: H
   alone reproduces `map_1`'s stored texts; `dF_U` on `diff_1`'s items reproduces `diff_1`'s stored `dF_U` texts on 20 items; each
   host alone reproduces `dist_1`'s; P1 and P2 with S as both donors add exactly zero. Cost: two runs of about 40 to 50 GPU-minutes
   each, side by side.
   Amended 2026-11-11 before launch, after the pre-launch review (`review_2026-11-11_diff2.md` on the tails branch, W1 and W2;
   the coordinator's edit). Rules (ii), (iii) and (iv) above are replaced; (i) stands.
   - Why (ii) changes: P1 is not the direct effect of what `dF_U` writes. The `U` fit's held-out error in `diff_1` was 0.561, so
     H's unembedding does not read T d as `main`'s reads d, and H's RMS at a row is not the average P1 divides by. Under (ii) as
     first written, a gain that is only `dF_U`'s direct effect on H's logits could print "the body takes part". The matched
     control is added: (P1H) the same vectors `dF_U` writes, Σ over the 16 layers of ρ·T·d, added once to H's final-norm input at
     the deciding rows, with no write inside the body; (P1H early) the same sum over layers 0 to 11, beside `dF_U` at layers 0 to
     11. P1 and P2 stay as the comparisons in published form.
   - (ii) as run, on the 160 edit items: "a direct write to the final norm accounts for it" when (`dF_U` − P1H) has an interval
     that holds 0 or lies below 0; "the body takes part" when that interval is above 0. For the early layers: "layers 12 to 15 use
     what is written at layers 0 to 11" when (`dF_U` at layers 0 to 11 − P1H early) has its interval above 0, else "no use of the
     early writes beyond their direct effect is shown". Beside it, for each of P1 and P2: "proxy tuning in main's readout reaches
     it" and "proxy tuning on body outputs reaches it" when (`dF_U` − that arm) has an interval that holds 0 or lies below 0, else
     "does not reach it".
   - (iii) as run: as first written, with an interval wholly below 0 also printing "does not", and the level fixed at 0.103.
   - (iv) as run: `diff_1`'s amended sentence for a map with the reference +0.206 in place of R and without the R line: carries
     (interval above 0 and mean at least 0.103), does not (mean below 0.052 or interval holds 0), else partly; a "does not" prints
     as not readable when the map's `transport_cosine` is below 0.5; a "carries" or "partly" is followed by "above no map" or not
     (against `dF_idH` at H, read from `diff_1`'s stored rows) and "follows the item" or not (its other-item control); and the
     scoring-rules clause.
   How the sentences are read, written 2026-11-11 while both runs were on GPUs and before any of their numbers was opened
   (AUDIT d §7; no threshold changes, the printed sentences stand): (i) a "partly" is read with its cause beside it, a gain
   below the line or a failed other-item control; the two are not the same finding. The 80 fresh items can settle whether
   `diff_1`'s gain was selection among five maps at half its size; they settle nothing about mechanism, single tasks or other
   hosts. (ii) Layers 0 to 11 hold about a fifth of what `dF_U` writes, so "no use of the early writes beyond their direct
   effect is shown" is a low-power null. "The body takes part" may be the last layer's MLP reacting to the layer-15 write; a
   direct-path control for layer 15 alone is not in this run and is owed before that sentence is built on. "A direct write to the
   final norm accounts for it" on 160 items leaves room for a body share of about 0.3 of the gain; the share P1H gives is
   quoted with its interval. (iii) The 50% and 10% hosts are not points on a distance axis from `main`: by its weights stage
   1's end is a separately trained network (`diff_1`; AUDIT d §4), and the two earlier hosts are read as two more networks with
   `main`'s tokenizer. (iv) No map has reached the 0.5 transport line, so a "does not" for a rotation map will print as "not
   readable"; that is the line working as written, and the plain difference is quoted beside it.
   Run 2026-11-11 (`JOURNAL.md`; `results/bytegraft/join/diff_2a/out/metrics.json` and `diff_2b/out/metrics.json` `steps.summary`,
   `steps.results.diff2`; `results/diff_2/recompute.json`): run A (g6e.2xlarge) and run B (g6e.4xlarge), 14 and 16 known answers
   passed. (i) fresh read: "holds": `dF_U` − H alone on the 80 fresh edit items +0.1875 (0.100 to 0.275), − `dF_U_other` +0.175
   (0.0875 to 0.2625); the `dF_U_late` note "holds". (ii) "a direct write to the final norm accounts for it" (`dF_U` − P1H −0.0125,
   −0.075 to +0.050; the share P1H gives 1.06, 0.76 to 1.46); "no use of the early writes beyond their direct effect is shown"
   (`dF_U_early` − P1H early +0.0125, through 0; a low-power null); "proxy tuning in main's readout does not reach it" (P1 0.144);
   "proxy tuning on body outputs reaches it" (P2 0.269). Layer 15 alone +0.031. (iii) both earlier hosts "reaches" (+0.225, +0.175),
   read as two more networks with `main`'s tokenizer, separately trained relative to `main` by their weights. (iv) `dF_proc` "carries;
   above no map; follows the item" (+0.150); `dF_Eproc` "not readable: this map does not carry main's own differences into H's"
   (+0.031). The surprise did not happen: P1H matches `dF_U`, so the join is a logit-level addition. Next: step 23.
23. **`diff_3`** (added 2026-11-11 after `diff_2`; written before its launch). Where does a host's body take part: the direct-path
   control on `main` (and, as planned, on H, with residual-stream rotations at middle layers; that part is not run).
   Conventional version: accept proxy tuning as the answer and stop, or train a stitching layer at a middle layer. Doing it: neither
   yet. `diff_2` showed that what crosses into a separately trained network is accounted for by a direct write to the final norm.
   The same control was never run on `main`, where every join of this study was read as the host's layers using the donor's writes
   (AUDIT §8.9). So the first question is on `main`; the trained layer waits for the closed-form answer.
   What runs. Run M, host `main`, the 200 word items: the replace-form join at the deciding rows (`deciding`, and its layers 0 to 11
   and 12 to 15 parts; stored rows of `srows_1` and `join_4` by gate, 20 items re-decoded as the known answer) against its
   direct-path controls: the same landed changes, Σ over the layer set of n(F's write) − n(`main`'s own write) at the deciding rows,
   added once to the final norm's input, with nothing written inside the body (three controls: all layers, 0 to 11, 12 to 15). Run H
   (the rotation maps at H against their direct-path controls, residual-stream rotations at middle layers) was planned and is not run
   (the coordinator's decision, 2026-11-11, after the owner asked whether the study was redoing published work): after `diff_2` the
   cross-network route is proxy tuning, and running published rotation forms there does not serve the mission; it becomes the
   closed-form comparison to run once if a connection found by local tests is ever claimed to engage a separately trained host's
   body. As planned it held, at H: `dF_proc` and `dF_proc` at layers 0 to 11 against their direct-path controls; per layer l in {5,
   8, 11} an orthogonal Procrustes rotation with one scale between `main`'s and H's residual states after layer l, applied to the
   donors' residual difference and added to H's residual at the deciding rows (Ariadne 2610.32581 and RISE use such rotations), each
   with its direct-path and other-item controls. Run M stays: it decides whether any join of phase 2 is internal, which no run has
   measured.
   Intention: the first measurement in this study, and none found in the literature passes, of whether a host's body uses a donor's
   writes or only passes them to the output, with the direct path taken out by a matched control, on `main`'s shared coordinates.
   Surprise: on `main` the direct write accounts for the join; then every result of phase 2 is an output-level effect and the
   mission's internal join has not been shown anywhere. What follows: body on `main` yes: internal joins need shared coordinates
   (after `diff_2`), and the target for connections found by agents is defined (make a separately trained host's body take part,
   scored against the direct-path control, with the trained layer as the existence check). Body on `main` no: the same target, set
   on `main`, where local tests are cheapest.
   Rules (frozen before launch; edit tasks, 160 items, strict, lenient beside, paired intervals). (m) On `main`, for each layer set:
   "the body takes part" when (join − its direct-path control) has its interval above 0; "a direct write to the final norm accounts
   for it" when the interval holds 0 or lies below 0; beside each, the share (control − `main` alone) / (join − `main` alone) with its
   interval. (h) Not run (Run H is not run). As written for it: at H, for each of `dF_proc`, `dF_proc` at layers 0 to 11 and the three
   residual rotations, against H alone "carries" (interval above 0, mean at least 0.103), "does not" (mean below 0.052 or interval
   holds 0 or lies below), else "partly"; then, unless "does not", "the body takes part" when (arm − its direct-path control) has its
   interval above 0, else "a direct write to the final norm accounts for it"; and for the residual rotations "follows the item" or not
   from the other-item control. Known answers (run M): the direct-path hook with `main`'s own writes as the donor's adds exactly zero;
   `main` alone reproduces `join_3`'s texts; the re-decoded `deciding` items reproduce `srows_1`'s; on a stub host whose body passes
   the added vector through unchanged the join equals its direct-path control. Cost: one run of about 25 GPU-minutes.
   Added 2026-11-11 before launch (the coordinator's edit): the comparison in published form on `main`, owed since research pass 7
   and never run. Arm `P2` on `main`: `diff_2`'s proxy tuning on body outputs (`main`'s logits plus `main`'s final norm and
   unembedding applied to F's last body state minus the same for S's, at the deciding rows). Why: `diff_2` showed that across
   separately trained networks the join is no more than this published method [`P2` is a token-readout form of proxy tuning, not the
   published byte-level form; correction above (m)] [corrected 2026-11-11, AUDIT e §8.7]. Whether the replace-form join on `main`,
   the
   study's first result, is more than it has not been measured; if it is not, phase 2 holds no result beyond proxy tuning. Rule
   (edit tasks, 160 items, strict, lenient beside, paired): "proxy tuning on body outputs reaches the join on main" when
   (`deciding` − `P2`) has an interval that holds 0 or lies below 0; else "the join on main is above proxy tuning on body
   outputs". Known answer: `P2` with S as both donors gives `main` alone's tokens. What follows: if the join is above proxy
   tuning and the body takes part, the internal join on shared coordinates is the study's one result that the published
   output-level method does not give, and the target for connections found by agents is to carry that part across coordinates.
   If proxy tuning reaches the join: say so plainly; the remaining unpublished ground is the agents' method itself and tasks
   no donor has as a skill (the character edits).
   Fourth line (the no-replications rule, added the same day before launch): the closest published experiments and what this run
   adds. (1) CMAP (2402.14811 §6) patches head outputs of a fine-tune into its base and reaches the fine-tune's level on a
   one-token entity-tracking answer; whether it separates a direct effect on the logits from use by later layers was not read
   (pass 6 read §6 for the patching claim only), and it has no free-running multi-token decode. (2) Proxy tuning's tables
   (2401.08565; 2506.14123 Table 8) use token-model expert pairs and report no activation join on the same items. This run adds:
   on the same 160 items and donors, the replace-form join against a direct write of the same landed changes and against proxy
   tuning. Its answer is in no published table found. It is 25 GPU-minutes on our own first result, not a new line of work.
   Settled before launch from the pre-launch review (`review_2026-11-11_diff3m.md`, 0 W, 0 C): "no share" also prints when the
   join's gain lies wholly below 0; "a direct write to the final norm accounts for it" prints both when the body adds nothing and
   when it works against the write (interval wholly below 0), so the difference is quoted with its sign beside the sentence.
   Run M run 2026-11-11 (`JOURNAL.md`; `results/bytegraft/join/diff_3m/out/metrics.json` `steps.summary`, `steps.results.diff3`;
   `results/diff_3/recompute.json`): 16 known answers passed; the joins are `join_4`'s stored rows, 20 of each re-decoded equal. On the
   160 edit items, strict equal to lenient: `main` alone 0.100; the join at the deciding rows 0.594, its direct-write control 0.263,
   join − control +0.331 (0.250 to 0.4125), printed "the body takes part; share 0.329 (0.171 to 0.481)"; layers 0 to 11: 0.250 against
   0.094 (the control −0.006 against `main` alone), +0.156 (0.0875 to 0.225), "the body takes part; share −0.042 (−0.353 to 0.211)";
   layers 12 to 15: 0.469 against 0.281, +0.1875 (0.106 to 0.275), "the body takes part; share 0.492 (0.292 to 0.689)". P2 0.256; join −
   P2 +0.3375 (0.2625 to 0.4125), "the join on main is above proxy tuning on body outputs". The controls end the text early on 32 to 62
   of 200 items, all wrong by both rules. The first surprise did not happen: on `main` the join is mostly internal. Run H: step 24.
24. **`diff_3` Run H, now run as the first job of a new line** (added 2026-11-11 after Run M; its arms and rule (h) were written under
   step 23 before Run M and are launched unchanged). The internal part across coordinates: closed-form rotations first.
   Part of the mission's sentence tested: "does something the host could not get", here the part of the join's gain that a direct
   write of the same
   vectors does not give [corrected 2026-11-11, AUDIT e §8.6]; it is also the conventional method that any connection found by
   agents must beat.
   Conventional version: a closed-form rotation of the residual stream between the two bases, applied to a fine-tune's displacement
   (Ariadne 2610.32581, RISE). Doing it: yes, once, first (the no-replications rule: the strongest conventional method goes into the
   first run of a line). It was set aside earlier today as a published form; Run M changed its value: there is now a measured
   quantity (+0.331 on `main`, the join over its direct-write control) [corrected 2026-11-11, AUDIT e §8.6], and whether a rotation
   carries it into a separately trained host is
   not in any table found.
   Fourth line, the closest published experiments: 2606.03280 (a linear translator between two Pythia sizes with cosine 0.97;
   additive injection stays at the no-injection baseline; no fine-tune difference, no direct-path control); RISE (rotation, whole
   states averaged at every step; gains of at most about 3.4 points; no direct-path control); Ariadne (the displacement through
   Procrustes maps compiled into weights; GSM8K +1.15 between two sizes; nothing at inference); 2209.02535 §5.2 (embedding-built map,
   replace form, above chance in 3 of 11). This run differs: the donors' per-step difference, at middle layers of a separately trained
   network, each arm scored against a direct write of the same vectors.
   Intention: the internal part of a join, measured against its direct-write control, crossing into a separately trained network
   without training. Surprise: a middle-layer rotation at H beats its control. If it does: the fresh read on `pair_1`'s 80 edit items,
   then the layer sweep; a closed-form map suffices for this target and agents are not needed for it. If none does: the target for
   connections found by agents is fixed and scored: (connector − its direct-write control) at H, reference +0.331 on `main`; the first
   agent trial runs with black-box search at an equal number of forward passes and a trained linear layer in the same job (research
   pass 9, C: no published agent has matched a gradient baseline at installing a skill; classical search beat pure LLM agents at equal
   evaluations in 2603.24647 Table 3; agents won where they chose units and a closed-form fit set the values, MAIA Table 2).
   Rule: (h) as written under step 23. Known answers as written there. Cost: about 50 GPU-minutes, one run. It gets its own narrow
   pre-launch review (requested).
   How the sentences are read (written before launch, after the pre-launch review, `review_2026-11-11_diff3h.md`: 0 W, 1 C, 4 N; the
   C is that the notes held no launch command, and the command used is the reviewer's draft checked with the launcher's dry mode):
   each rotation's held-out error and transport cosine are quoted beside its sentence. A "does not" from a rotation that fits no better
   than no map is a statement about that map, not about H's body. (This step's text reached this file at about 18:40Z, after Run H's
   launch at 18:34:32Z; rule (h), its arms and its known answers were in this file under step 23 before the launch, unchanged.)
   How rule (h)'s sentences are read, written 2026-11-11 while Run H was on a GPU and before any of its numbers was opened
   (AUDIT e §7; no threshold changes): (arm − its direct-write control) is quoted with its interval for every arm, also where
   the arm's own sentence is "does not", because on `main` the early writes acted only through the host's layers; (control − H
   alone) is quoted beside every "the body takes part", since a control that harms the host can produce that sentence by
   itself; `dF_proc` at layers 0 to 11 has no other-item control, so a "carries" from it is not shown to follow the item; a
   rotation whose held-out error is no better than the mean predictor's is read as "not readable for this map".
   Decision 2026-11-11 (the coordinator), while Run H was on a GPU: the join line closes with Run H and the fifth audit. Proxy
   tuning with the byte experts in its own form (`PT`) is not built. The builder's analysis (`NOTES_join.md`, "PT, not built"):
   the probability that a byte model's continuation starts with a token's bytes is a sum over 2^(n−1) boundary paths, the
   library reads these models at batch 1, and the single-parse approximation costs about 400 GPU-minutes at 32 candidates. Its
   answer is expected, not measured, to be near the donor's 0.631 on `main` (if `main`'s next-byte distribution is close to S's, host + F − S is about F; that closeness was not measured) [corrected 2026-11-11, coordinator, after AUDIT e §8.12], and no claim is made that
   needs it. What the line leaves ("State of the evidence", (m) with its correction): the join reaches the donor's level on
   shared coordinates, about two thirds of its gain through the host's layers; across separately trained networks only an
   output-level part is shown, which is a weaker form of a published method. No sentence says a join is above proxy tuning.
   Run H run 2026-11-11 (`JOURNAL.md`; `results/bytegraft/join/diff_3h/out/metrics.json` `steps.summary.sentences`,
   `steps.results.diff3`): 18 known answers passed; 75 minutes against the plan's 53 for the decodes. `dF_proc` 0.225 against its
   direct-write control's 0.325 ("carries; a direct write to the final norm accounts for it"); at layers 0 to 11 both 0.075 ("does
   not"); residual rotations at layers 5 and 8 "does not; does not follow the item"; at layer 11 0.194, +0.0875 over its control, "carries;
   the body takes part; does not follow the item" (+0.050 over its other-item control on 80 items, interval through 0). Next: step 26.
25. **`chain_1`** (added 2026-11-11, written before its launch; the first step of a new line: the character edits). The text
   route at 1B: the models' own three tasks composed through text.
   Part of the mission's sentence tested: none directly. Reason: it is the conventional method of the new line and runs first
   (the no-replications rule); it decides whether the target exists before any connection or agent is spent on it. The
   character edits are the one task here that no model, LoRA or join performs (all at or below 0.25) and that no donor has,
   so the published output-level method cannot supply it.
   Conventional version: this is it: prompting in three stages, spell the word, edit letter by letter, rebuild the word
   (ToCAD, 2502.08180). Doing it: yes, once.
   Fourth line, the closest published experiments (research pass 9, A): ToCAD Table 1, Llama 3-8B and Gemma 2-9B,
   instruction-tuned, no training: 4-shot deletion/insertion/substitution 0.572/0.071/0.331 to 0.722/0.638/0.732 with the three
   stages; stage accuracies 0.99, 0.89 to 0.94, 0.64 to 0.69 (Table 2); no swap task. EXECUTE Table 2: Llama 3.3 70B reads 95.5
   to 98.9 on the four edits when each letter is its own unit. BLT Table 3: an 8B byte model spells at 99.9 and reads 7.6 on
   insertion. This run differs: 1B base models (the byte model F and the token model O), and the stages are tasks the models
   already perform in the bank's own formats (`spell`, the word-level edit of the matching kind applied to the letter
   sequence, `spell_inverse`), so nothing is taught by the prompt. Not in any table found: whether a 1B model holds the three
   procedures.
   What runs: F and O on the 160 character-edit items of `join_3` (40 per task): the direct route (stored rows by gate); the
   chain (each stage's output is the next stage's input, no repair); each stage alone on true inputs. Plain decodes, no hooks.
   Intention: whether a 1B byte model that fails character edits in one pass performs them when its own spelling, word-edit
   and rebuilding skills are chained. Surprise: the chain reads 0.40 or more in F. Then the target for the mission is defined:
   the same composition in one pass, by connections between the three procedures inside the model, found by local tests; the
   text chain is its reference and its ceiling, a fine-tune on 500 examples per subtask (2609.00463 Table 6: 84 to 99) the
   trained ceiling. If the chain fails: the weakest stage is named, the edits are not available by composition at 1B, and the
   line closes; what remains of the mission's distinctive part is then agents against gradient and black-box baselines on a
   skill install (pass 9, C), decided before any build.
   Rule (frozen before launch; four tasks, 160 items, strict, lenient beside, mean of task means, paired intervals), per
   model: "the chain is above the direct route" when (chain − direct) has its interval above 0; "the three procedures compose
   at 1B" when also the chain reads at least 0.40, "partly" when above direct and under 0.40; the weakest stage by its accuracy
   on true inputs is printed, and for the chain's wrong answers the stage where the first error enters and how many answers
   equal the unedited word. Known answers: the direct re-decodes reproduce `join_3`'s rows; each stage's prompt equals the
   bank's own prompt for that task; the bank's word-edit function applied to the true spelling gives each item's gold. Cost:
   about 25 GPU-minutes.
   Run 2026-11-11 as `chain_2` (`chain_1` exited at start; `JOURNAL.md`; `results/bytegraft/chain/chain_2/out/metrics.json`
   `steps.results.chain`): the chain reads 0.050 (F) and 0.006 (O); chain − direct −0.094 (−0.1625 to −0.0375) in F, −0.031 in O;
   printed "the chain is not above the direct route" for both; weakest stage rebuilding the word (F 0.1125, O 0.050); editing the true
   letter sequence F 0.331, O 0.100. The line closes.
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
12. **Next after `join_1`** (added 2026-11-11; (a) and (d) ran as `join_2`, `JOURNAL.md`: joined 0.485 (0.472 by the strict rule)
   on 600 published items on which nothing was fitted or chosen (41 of them decoded before by F and by O alone, never joined), the
   assembled token model 0.500 (0.487 by the strict rule), no interference [corrected 2026-11-11, AUDIT §8.15, §8.18]; (b) is
   `olora_2`, running), each with its line: (a) the same join read once on items no job has decoded (the
   published items; 41 of them had been decoded by F and by O alone, never joined) [corrected 2026-11-11, AUDIT §8.15], all heads only, to hold the number; conventional and done once because the claim rests on it. (b) The
   comparison in the field's form: a rank-1 LoRA trained on O itself with phase 1's data and budget; done once. (c) What the
   attention writes do not carry: spelling and contains_word; one bench question per task (which rows or which sublayer close the
   gap from the joined 0.55 and 0.62 to F's 0.95). (d) The assembled token model: the join plus the match connection
   (`bench_q1/match_contains_o.json`: 0.53 to 0.95) in one host, scored over the 12 tasks; intention: the first system of two
   networks joined by two kinds of connection, each tested alone first. Surprise: the two do not interfere.
11. **`join_1`** (added 2026-11-10 after `heads_1`). Run 2026-11-11 (`JOURNAL.md`): free running over 340 dev items, the token model
   alone 0.192 over the 12 tasks, joined to F 0.390, joined to the donor without the skill 0.167, with the LoRA patch inside it
   0.296, F alone 0.492; on the five word tasks 0.220, 0.595, 0.210, 0.540, 0.770. The plan as written follows. The joined system answering whole items. Host O (untouched), donor F running
   beside it on the same text at every step of generation; F's attention head writes carried at matched rows; the host writes
   every token. Conditions: O alone; joined with all 256 heads, with the top 32 and top 64 of `heads_1`'s order (fixed in advance);
   joined with S as donor (no skill); O + P0 alone; F alone. Dev items of all 12 tasks, scored as every earlier decode. Conventional
   version: none found for a byte model's attention writes driving a token model's generation; the parts are CMAP and plain
   decoding. Intention: the first whole-task score of two networks joined with no training, against each parent, the LoRA patch
   and the no-skill join. Surprise: the joined token model reaches F's level on the word tasks and loses nothing elsewhere. If the
   teacher-forced gain does not survive free running, the join breaks once the host's own text departs from what the donor
   expects, and the step is to find where. Then the letter wire and the match wire go into the same host (the assembled system).
10. **`heads_1`** (added 2026-11-10 after `tails_2`). Run 2026-11-10 (`JOURNAL.md`): carried into the untouched token model, all of
   F's head writes make it pick the gold token on 0.88 of 48 items it had wrong (LoRA patch 0.65, the donor without the skill 0.00;
   the items were chosen because F answers them, so the comparison with the LoRA patch favours F)
   [corrected 2026-11-11, AUDIT §8.9]; in S they give 0.85 of F's advantage; the crossing is spread (top 16 heads 0.44 to 0.48, top 64 0.67 to 0.76); F and P0
   share 10 of their top 16 heads (both orders are built from S's gradient, so a shared route is not shown until the overlap beats
   an order built from the same gradient with a third donor) [corrected 2026-11-11, AUDIT §8.8, §8.10]. The plan as written follows. The crossing counted in attention's unit, with the lesson of `tails_2` built
   in. A head event is one attention head's write at one layer (16 layers by 16 heads, at every row up to the deciding row). On a fit
   half of the items, rank the 256 heads by how much of the donor's advantage arrives in S when that head's write alone is carried
   over (and by leave-one-out from all heads); on the test half carry the top k heads, k from 1 to 256, with the same heads for every
   item. References printed beside every share: all heads (0.81 of F's advantage in `tails_2`), k random heads (three draws) and the
   bottom k of the same order. As built (`7a0b1f70f`, `NOTES_heads.md`) the guard against `tails_2`'s overshoot is that the set is
   fixed on fit items and read on held-out items; the donor's run on another prompt is not built (rows of two prompts do not line
   up in general), and in part 2 the donor without the skill is S. Conventional version: activation patching per head between a fine-tune and its
   base (CMAP), which this is; what is added is the count on held-out items against a mismatched-donor control, and the two donors F
   and P0 beside each other. Intention: the smallest fixed set of attention heads whose writes, carried from F, give S most of F's
   advantage, small enough that one agent per head can describe and rebuild it. Surprise: under ten heads carry most of it, and they
   are the heads that move the per-word state of `pointer_1`. If it takes most of the 256, the crossing is spread over attention and
   a graft into this host is built at rows (connectors), not at heads.
   Hosts (added after research pass 6): S, and the token model O and O + P0, with F running beside them on the same text; rows
   matched by byte spans as in `pointer_1`. Into O this is a join of two networks in which the donor supplies a computation and the
   host's later layers use it (`heads_1` did not separate this: no arm splits O's MLPs from the direct path of F's late writes to
   O's unembedding) [corrected 2026-11-11, AUDIT §8.9]. Its comparison is the same host with the LoRA patch (O 22.00, O + P0 33.67 on the published items).
6. **`pointer_2`** (G5; added 2026-11-10 after `pointer_1`). Run 2026-11-10 (`JOURNAL.md`): in F one direction moves a deletion to a
   third word on 7 of 12 test pairs, as full rows do (6 of 12), controls 0 (del_word, 12 pairs from about 6 sentences; the frozen
   reading pooled over tasks was "ceiling below the line" in every model) [corrected 2026-11-11, AUDIT §8.6]; the patched models clear with it (10 of 10, 11 of 12)
   but do not set (0, 3); insertion is not moved by any word-row write. The plan as written follows. The per-word state as a direction: for one word in one sentence, its row
   when it is the operand minus its row when it is not (the two prompts of a pair), averaged over a fit half of the sentences at the
   point where `pointer_1`'s swap is strongest. Test half: add it at a third word's row (is that word edited too), subtract it at the
   operand's word (does the edit stop), against a random direction of equal norm and a difference taken between unrelated words;
   both word rows swapped together (known answer: the edit follows); the direction of one task used in another; F's direction used
   in O + P0 and S + P0. A few hundred decodes, about ten GPU-minutes (assumed). Conventional version: train a probe or a rotation
   for the variable. Doing it: no. Intention: one vector that makes a model edit the word at whichever row it is added to, shared by
   a byte model and a token model; that is the address a connector opens on (step 4's condition). Surprise: it holds across tasks and
   from F into O + P0; then every word-level connector uses this one address. If no direction does it, the condition is read from
   the full row or from the operand match itself.
The text route and CALM are run when a connector exists, not before. Research pass 5 is done: `research_pass_2026-11-10b.md`.

## What is already published, and what is not (research pass 5)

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

Published: letters present in a token, and its first letter, readable from token embedding rows (Kaushal and Mahowald; Hiraoka and
Okazaki); connectors trained end to end from a frozen donor into a frozen host at several depths (CALM; C2C, PLatour); swaps of a
variable within one model (DAS 2303.02536; binding IDs 2310.17191); alignment of two small networks by swapping a variable (Model
Alignment Search); a byte front end trained against a frozen token body (Bolmo's Stage 1, which is S); agents writing algorithms into
one model's weights with no gradients (the GRAFT post of 8 Nov 2026, earlier weight-space programming); agents moving a fine-tune's
change within one lineage (rule-transplant, 9 Nov 2026; across architectures it failed without guidance).
Not shown in anything read: agents joining two different networks; unit labels at scale used to align or connect two models; a swap of
a shared variable between two pretrained models of different families or interfaces; a "which word to edit" variable in an editing
task or in a byte-level model; the text-against-role test (the top-activating text of a variable's units fails to predict a swap that
the role description predicts); connectors found by local tests, few of them, across a byte and token interface.

Added 2026-11-10 (Tigges et al., Goodfire, "Neurons as an Interpretable Basis", read in full, `LIT_surgery.md` §4a). Published, in one
mixture-of-experts model: zeroing the weakest 92.2% of routed neuron activations per token costs 2.9% in loss; 69% of neuron poles
have one mode holding at least 90% of their effect; agent-written descriptions of single neurons pass held-out tests (detection 0.946
against random text, simulation 73% of a perfect reader from p99.9 up); readers tell a neuron's meanings apart through their gate; an
agent harness with an activation server improves a description against a metric. Not in it: a second network, a weight edit, a
connection between networks, checkpoints of one lineage, a dense, post-norm or byte-level model. So unit labels at scale are now
published for one model; their use to align or connect two models is still not shown in anything read.

Added 2026-11-10 (research pass 6, `research_pass_2026-11-10c.md`, read in full by the coordinator; 42 queries, 20 papers).
- The connector's write is a known technique: a class-mean direction added at the last layer sets the next token (Park et al.
  2311.03658; Im and Li 2502.02716); at a token model's last row it is an offset on the logits up to the final norm (the form of
  proxy tuning, 2401.08565). Another network's raw state written into a host with no training is published (Ramesh and Li
  2501.14082); class-mean letter vectors in a subword model after training it to hold them is type-level IIT (Huang et al.
  2212.09897). Not found: a probe's letter from a byte encoder written into a frozen host; a patching study of the row that sets the
  next letter. The pass's judgment, which we take: at the last layer the joined system is a probe plus a late write; the word
  "connection" holds only if the write beats adding the probe's letter to the logits, or if the host computes with what is written
  (a write at a middle layer on a task that uses the letter).
- The per-word state has a published form: binding identifiers at an item's own rows, moved by patching them or by one direction
  (2310.17191, 2409.05448, 2510.06182), read late at the answer (2505.14685); the operand-row curve is the "instruction onset"
  (2511.10694). Not found: such a state for word edits, in a byte model, or swapped from a byte model into a token model with no map.
- The neuron count's nearest neighbour copies about 5% of MLP neurons from an aligned model into its base and reports 56 to 134% of
  the gain (Chen et al. 2406.14144), for a fine-tune that only rescales those neurons; head outputs patched from a fine-tune into
  its base is CMAP (2402.14811). Shabalin and Piotrowski (2610.24521) report that keeping the top neurons with no correction fails
  in a model with a norm after the MLP, which is what `tails_2` part B found on ours.

Added 2026-11-11 (research pass 7, `research_pass_2026-11-11a.md`, read in full by the coordinator; 63 searches, 15 PDFs). Five
claims tested; three narrowed, two not found, none killed. Read levels as the file states them.
- Patching between two models with different tokenizations, rows matched by character span, no learned map: narrowed. Nearest:
  2608.27115 (PARTIAL: abstract, §5, App. G) patches residuals between monolingual models with separate vocabularies at word
  positions found per tokenizer, but through a Procrustes rotation, and the unrotated residual falls below chance; 2501.14082 (held,
  §4 and Table 4 re-read) writes one model's last-token state into a model with another tokenizer with no map, at the last token
  only. Neither joins a byte model and a subword model, matches rows by character span along the sequence, or patches head outputs.
  The pass's reviewer: our no-map patch works because S and F share O's body and S's encoder was trained to match O (Bolmo stage 1),
  so the new part is only a pair built to be patchable.
- A donor run beside the host at every decoding step, head outputs replaced, scored as accuracy against a LoRA on the host:
  narrowed. Nearest: 2406.14144 §3.2 (held from pass 6, read in full there by a subagent; §3.2 re-read): "dynamic activation
  patching" replaces about 5% of MLP neurons from a DPO donor at every step; neurons, one tokenizer, an (IA)3 fine-tune, no LoRA on
  the host as comparison. Head outputs from a fine-tune into its base are CMAP (2402.14811, held), on a one-token answer.
- A per-letter or per-digit read from a byte encoder written into a frozen subword model: not found (10 queries in this pass, 15 in
  pass 6). Nearest: type-level IIT (2212.09897, held, FULL) trains the host; Levy and Geva (2410.11781, PARTIAL §3.3) write a
  probe-defined digit inside one model.
- A joined system that outputs an answer neither model outputs: narrowed. Inside one model it is published with oracle selection
  over layer pairs (Patchscopes 2401.06102 §5, back-patching 2406.12775, CoT-state patching 2604.23351 Table 2; all PARTIAL). Across
  models, 2501.14082 Table 4 scores above both single models on most pairs with no map, as aggregate scores, not as items both
  models miss.
- LLM agents that find or build connections between two networks with local tests: not found (13 queries). Nearest: evolutionary
  data-flow merging (Akiba et al. 2403.13187, PARTIAL §2.2, §3.1, Table 1): CMA-ES chooses layer paths between two fine-tunes of one
  base, scored on end-to-end accuracy; no LLM agent, no local tests.
Comparisons the pass says are owed: (1) for the join, proxy tuning (2401.08565, the logit form of a co-running donor) and the donor's
own output; F alone stands beside every join and is above it (`join_3`: 0.510 against 0.456 over the 12 tasks), and proxy tuning has
not been run. (2) An item-level "both miss" count with a selection-free rule: now in `JOURNAL.md`, the note under `join_3`, (a)
(230 items both O and F miss; the F join right on 34, 15 of them contains_char "Yes" items; O + P0 right on 35, 20 of them
contains_char "Yes" items, where it answers "Yes" on 39 of 40; 9 of the F join's 15 are words of 1 to 3 letters, and on 20 fresh
words of 4 or more letters the join reads 10 of 20, `results/pair_1/readouts.json` [corrected 2026-11-11, pair_1]). (3) For agents, a black-box search at an equal number of
evaluations, in 2403.13187's form.

Added 2026-11-11 for step 21 (each read on 2026-11-11 for the claim stated, nothing more).
- Lee, Weber, Viégas and Wattenberg, "Shared Global and Local Geometry of Language Model Embeddings" (arXiv 2503.21073 v3; §6 read
  in full text). Emb2Emb fits, by least squares, a linear map from one model's unembedding vectors of 100,000 sampled tokens to
  another model's, and adds a source model's steering vector, so mapped and scaled, to the target's hidden state at one layer;
  shown from Llama3 1B and 3B into 8B and between GPT2 sizes, where the mapped vector steers much as the target's own. One fixed
  vector per behaviour; no donor runs beside the target.
- Lin, Balasubramanian, Liu, Kandpal and Vu, "Efficient Model Development through Fine-tuning Transfer" (arXiv 2503.20110 v2; §4.1,
  §4.2 and Table 3 read). The weight difference of a fine-tune (fine-tuned minus base) of one model version is added to another
  version's base. On five public OLMo 2 7B checkpoints (stage 1 at 300K, 600K and 929K steps; stage 2 at 6K and 12K), each
  fine-tuned on Tülu 3 math data, GSM8K at the end of stage 1 reads 24.4 alone, 24.0 with the end-of-stage-2 difference and 60.4
  fine-tuned directly. The three stage 1 checkpoints form one group and the two stage 2 checkpoints another; the paper: "transferring
  between these two groups can degrade performance". The stage 1 checkpoints do not benefit from the stage 2 differences, and the
  stage 2 checkpoints typically benefit only from the end-of-stage-1 difference (end of stage 2: 65.5 alone, 70.3 with it).
- Oozeer et al., "Activation Space Interventions Can Be Transferred Between Large Language Models" (arXiv 2503.04429; abstract only
  read): interventions such as steering moved between models of the Llama, Qwen and Gemma families by mappings learned between
  their activation spaces, autoencoders among them. (Read in full for the claim by research pass 8, below.)

Added 2026-11-11 (research pass 8, `research_pass_2026-11-11b.md`; 48 web searches and 16 arXiv listing queries; 21 PDFs, 38 abstracts
and 1 page read). Four claims behind `diff_1`: two narrowed, one published in weight form, one not found. Read levels as the pass
states them; they are the literature agent's, except Ariadne's lines on its method and ablations, which the coordinator read.
- Claim A, a donor and its base beside a host whose coordinates differ, their per-step activation difference added through a map,
  no training: narrowed, not found as stated (30 queries). Its parts are published. RISE (Huang et al., TACL 2026; PARTIAL) runs
  models of other families beside a central model at every decoding step, lines up their tokens by shared characters, maps their
  hidden states by an orthogonal Procrustes rotation fitted on 100,000 corpus tokens and averages them in, with no training. Ariadne
  (Rinaldi et al., 2610.32581; PARTIAL) maps a fine-tune's activation displacement into a target base of another width by per-block
  Procrustes maps and compiles it into down_proj, training-free (Qwen2.5: IFEval +18.15, GSM8K +1.15); in its ablations a ridge map
  stays behind Procrustes and the absolute fine-tuned activation behind the displacement. Oozeer et al. (2503.04429; FULL for the
  claim) carry activations through trained autoencoder or affine maps, in replace form at one layer. CAST (2510.17902; FULL) carries a
  LoRA's per-token delta through trained projections. Fixed vectors through fitted maps: 2611.12675 and others. Logit forms: proxy
  tuning (2401.08565, held), Contrastive Decoding Diffing (2605.25902, ABSTRACT). A hidden-state form of proxy tuning: not found.
- Claim B, a map built only from embedding or unembedding matrices, used to carry activations: narrowed (12 queries). Dar et al.
  (2209.02535 §5.2; FULL for the claim) send GPT-2 medium hidden states through E_A E_B⁺ into a GPT-2 base's last layers, in replace
  form, above chance in 3 of 11 runs; Emb2Emb (2503.21073, held) moves fixed vectors.
- Claim C, moving a fine-tune to a base that does not share coordinates, without training: published in weight form, with the far
  case reported weak or failing (13 queries): data-free re-basin (2505.22697), closed-form functional transfer (2602.12952,
  2605.28444, 2610.32581), data-free LoRA projection (2508.05232); 2503.20110 §4.2 (held) is `diff_1`'s `wdiff` arm at 7B. Not found:
  an inference-time version that runs the old fine-tune and its base beside the new base.
- Claim D, LLM agents that find, build and verify connections between two networks: not found (9 queries; the new items are a
  benchmark, evolutionary merging and one-model agents).
Correction to pass 7's claim 1 (pass 8 §5): RISE lines up tokens of two tokenizers by the fraction of shared characters and fuses
hidden states across them at every decoding step, so joining hidden states across tokenizers with rows matched by character span is
published; pass 7's claim 1 keeps only the absence of a map and the byte/subword pair.
Comparisons the pass says are owed (its §6): for claim A, proxy tuning (H's logits + F's − S's; F and S emit bytes and H tokens, so
token probabilities must be built from byte probabilities), RISE's rotation fitted on a corpus, Ariadne's displacement compiled into
H's down_proj, (act) with an orthogonal Procrustes map in place of ridge, and the trained maps (CAST; 2503.04429; comparison 4 covers
the trained linear layer); for claim B, the embedding-space kernel E_main E_H⁺ in its replace form and in the difference form, and a
Procrustes rotation on the shared embedding rows as a variant of (E); for claim C, `wdiff` (in `diff_1`), TransFusion's re-basin of
W_F − W_S before adding (between checkpoints of one run the matching should be near the identity, itself a check), and GradFix (W_F −
W_S masked by the sign of H's gradients on a few labeled items). A label-free check before unblinding: the coverage score of each F −
S against the (act) fit data (2611.12675 §5). If a join carries, the allowed sentence is "not found in the 42 claim A and B queries of
research pass 8", never "first" (§8.5); a failed `wdiff` across the stage boundary is not new (§8.6).

Added 2026-11-11, found by the owner's check, missed by passes 1 to 8 (no pass searched byte-level proxy tuning). Hayase, Liu, Smith
and Oh, "Sampling from Your Language Model One Byte at a Time" (ByteSampler), arXiv 2506.14123 (v3, 7 May 2026; §4.4, Table 8 and App.
B.3 read by the coordinator for this claim, and checked here). It converts a model with a BPE
tokenizer into a byte-level model at inference, so that models with different tokenizers can be combined. §4.4, "Byte-Level
Proxy-Tuning", proxy-tunes Llama-3.1-8B with Olmo2-1B-Instruct as expert and Olmo2-1B as anti-expert through that byte interface:
GSM8K 55.3 for the base alone, 51.9 for the expert alone, 76.6 proxy-tuned; MMLU 27.8, 35.2 and 59.5 (Table 8). So proxy tuning
across tokenizers through a byte interface is published. Research pass 8's sentence that a join which carries may be called "not
found in the 42 claim A and B queries" does not cover `diff_2`'s output-level result, which is this method's form (see
`research_pass_2026-11-11b.md` §8, the dated line under sentence 5).

Added 2026-11-11 (research pass 9, `research_pass_2026-11-11c.md`; 33 web searches, 3 arXiv API abstract queries, 2 fetch-tool page
reads; 20 PDFs (19 papers) read; read levels as the pass states them: FULL, PARTIAL with sections named, ABSTRACT, SUMMARY). The
experiments behind character edits, composition of two frozen models, and agent surgery, each paper's experiment and not only its
claim. Its first line: character edits at 1B without training are open at 1B, bounded by three published tables (BLT 8B Table 3,
PARTIAL: spelling 99.9 with character insertion 7.6 and swap 11.5; Toppling 2609.00463 Table 6, FULL: a byte model fine-tuned on 500
examples per subtask reads 91.4 to 98.5 on the four edits at 100M, a Bolmo-like hierarchy at 400M 84.4 to 95.7; ToCAD 2502.08180 Table
1, PARTIAL, and EXECUTE 2505.17784 Table 2, PARTIAL: prompting procedures give them at 8B to 70B with no training).
- Open (A, character edits): no published per-task table for the four character edits at 1B, for any token, byte or patch model, with
  or without training (Bolmo 1B reports only the average, 60.0); whether a 1B base token model (O) does the edits when the word is
  given as separate letters is not published (ToCAD's smallest model is 8B instruction-tuned, EXECUTE's cipher result 70B), and this
  one number decides whether O holds the procedure; a frozen 1B token decoder with a byte or character side network scored on CUTE
  edits: not found (9 queries over passes 5 and 9); why edits fail where spelling works: published accounts are behavioral (ToCAD
  Tables 2, 3), architectural (Toppling Table 2) and data share (Bolmo App. C), and no activation-level study of an edit failure was
  found.
- Do not run (A): a run to show a byte model has the letters yet fails the edits (BLT Table 3; CUTE §5.3); a fine-tune of F or S on
  about 500 examples per subtask to show a byte model can learn the edits (Toppling Table 6; only as the trained ceiling beside a
  join, never as a finding); a large-data SFT or LoRA on O to show token models can learn edits (CWUM Table 4, PARTIAL, 7B, 20,000 per
  task, above 90); CoT prompting expected to fix reversal or insertion (CWUM Table 5; ToCAD Table 1).
- Open (B, composition): a join with both parts at about 0 on a task, made with no training, is published only where the information
  is split across two prompts (Ramesh and Li 2501.14082, held), and there the single model given all the text scores higher; nothing
  like it for character edits or a byte/token pair. CALM's neither-part result (84.3; 2401.02412, PARTIAL) has no random-donor, LoRA
  or text-route control and no stated parameter or step count for that task. Training-free joins above both parts are published at the
  logit level (proxy tuning 2401.08565, PARTIAL; ByteSampler 2506.14123, held), where each part already partly has the skill.
- Do not run (B): a random or untrained donor, or an equal-parameter LoRA, presented as a finding (CALM Table 5 has both; they are
  controls in our first job); proxy tuning presented as new on a task where the expert already has the skill (2401.08565, 2506.14123,
  our `diff_2`); a training-free activation join with information split across two inputs (2501.14082).
- Open (C, agents): an agent matching or beating a gradient baseline at equal data on installing a skill into a language model: not
  found (the one head-to-head on a skill repair favors LoRA, 48 against 46 of 48; README only); where agents matched or beat gradient
  fitting at equal data, the task was choosing units followed by a refit (MAIA 2404.14394 Table 2, PARTIAL: 0.837 against 0.757) or
  storing facts with a closed-form solve (a README); agent against black-box search at equal evaluations: the one controlled study
  (2603.24647 Table 3, PARTIAL) has CMA-ES and TPE ahead of pure LLM agents and a hybrid ahead of both, and none exists for surgery or
  connectors; agents that join two networks: still not found (7 queries here).
- Do not run (C): an agent editing one model to stop a single failure that is easy to locate (Takehi et al.; Hu et al. 2611.09382,
  PARTIAL); an agent run reported without CMA-ES or random search at equal evaluations (2603.24647).
- Its ranked candidates (D): the text route on O and F at 1B for the four character edits (beside ToCAD Table 1 and EXECUTE Table 2);
  connectors from the encoder's per-byte states into O found by local tests, with CALM and an equal-size LoRA in the same first job;
  agents choosing connector sites against CMA-ES and random search at equal forward passes; an activation-level study of F's edit
  failures; proxy tuning F − S into O on the character edits, as the conventional output-level baseline inside any character-edit
  join's first job.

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
script-mode jobs, scoring on O (`--part otransfer`) and on fresh items (`--part fresh`), and the launch rules (`HANDOFF.md` §0 (d), §8).

## Risks, stated plainly

- Gradient descent sets values better than agents did in phase 1.
- A trained cross-attention connector may win outright.
- The character tasks may be limited by something other than information.
