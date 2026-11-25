# BYTEGRAFT, phase 2: closed steps and the evidence items behind the state, moved verbatim from `GRAFT.md` on 2026-11-12

`GRAFT.md` keeps the state lines (0) to (3), how we work, and the open builds (steps 31 on). Nothing here was reworded; the
lettered items and the steps 1 to 30 are as they stood at `4cf38b1b6`. Corrections made later are made here.

## State of the evidence: the lettered items

### Under (1), what holds on shared coordinates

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

### Under (2), the output-level part

(j) `diff_1`, host H (stage 1's end): the frozen rule prints "not readable" (its reference on `main` read −0.025 strict). Exploratory:
F's difference from S added after H's norm at the deciding rows through `U`, the map built from the two unembedding matrices, raises
the edit tasks from 0.075 to 0.281 (+0.206, 0.150 to 0.263; one of five maps); `Upts` (Emb2Emb) and `wdiff` (2503.20110) give 0.000
(`results/bytegraft/join/diff_1/out/metrics.json` `steps.results.diff.differences`).
(k) `diff_2`: on 80 fresh edit items 0.075 to 0.263 (+0.1875, 0.100 to 0.275), − other item +0.175 (0.100 to 0.2625 with independent
task draws; printed 0.0875; AUDIT h2). The same
vectors written once to the final norm's input (P1H) read 0.294 (`dF_U` − P1H −0.0125, −0.075 to +0.050; share 1.06, 0.76 to 1.46):
the body adds no accuracy that is shown; `P2` 0.269 (`results/bytegraft/join/diff_2a/out/metrics.json` `steps.results.diff2`). It
reaches the 50% and 10% checkpoints (+0.225, 0.169 to 0.281; +0.175, 0.119 to 0.231; `diff_2b` `steps.results.diff2.hosts`).


### Under (3), what is open and what does not hold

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

## First steps 1 to 30 (2026-11-10 to 2026-11-12), each with its three lines and its outcome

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
