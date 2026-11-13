"""BYTEGRAFT editor loop: one LLM run against one kernel and one scorer (SPEC 9.2 to 9.6).

This process holds the API key and both pipes, and it has no GPU, no weights and no torch. It starts the
scorer and the kernel as separate processes. Backends: `anthropic` for real runs, `script` for tests, which
replays a JSON list of steps with no network, so every path can run in a dry run.

One turn is one API reply. Before acting on a reply the loop has written it to the record, and before running
a tool it has written the intent, so an instance lost mid-turn leaves a record with a lost intent, which resume
reports to the editor.

Exit codes: 0, the run closed and `result.json` holds its result. 75, resumable: an outage, or a spend limit.
Relaunch on attempt_2 with resume_from set. 1 for a scripted run whose step failed: the script backend stops at the first cell that
raises or the first `check`, `commit` or `reset` that returns an error, unless that step carries "may_fail", and `result.json` names
the step (`failed_step`; components_3 ran on with every step failing and exited 0, 2026-11-10). Anything else is a failure with a
traceback.

The history is append-only: refusals and cut replies are dropped from it before they enter, nothing is edited
afterwards, and a handoff is a new conversation. Prompt caching and preserved thinking both need this.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from infra.pg.bytegraft_items import read_jsonl
from infra.pg.bytegraft_kernel import KernelHost, cut, make_control
from infra.pg.bytegraft_scorer import budget_line, first_limit, utc_now
from infra.pg import neurons_llm
from infra.pg.neurons_llm import Retryable, anthropic_usage, call_with_retry

EXIT_RESUMABLE = 75
EXIT_SCRIPT_FAILED = 1
API_ROUND_SLEEP_S = 60      # between rounds of call_with_retry, while the outage window lasts

# SPEC 9.5. Version 1 ran the smoke; version 3, below, runs the known-answer run R1. Version 2 (v2.5) adds the circuit hypothesis, the
# neuron map, the coherence line and the line on writing down the unexpected (reworded 2026-11-08, before any run used it);
# the dry run compares it with the spec byte by byte. A new version gets a new name and its own hash.
# The placeholders {notes and bank paths from earlier rounds} and {angle} are template keys that goal_text() replaces; the editor never reads them.
GOAL_V1 = """You are a surgeon on a language model. Your goal: give model S a text-editing skill it lacks: following a literal instruction to edit the words or letters of a text.
Score: mean percent correct on 12 tasks, on fresh words, with your patch at or under {cap} stored numbers. Fewer numbers break ties.
Model F has the skill: it scores {C_F} on these tasks, and S scores {C_S}.
You start from patch P0 ({chain}, {C_P0}), already loaded. reset() returns to S. A patch applies to S alone.

Every tool is open. Read weights, run the model, take gradients, write values, fit, solve, search, chain them.
Fresh words and 12 tasks mean a format habit will not carry. Other skills are read at the end and count too; guard_proxy shows a sample.
One dev read takes about {t_dev} s, and a 5M-token fit about {t_fit} s, so plan each read to teach you something.
check is a fresh set you may read 3 times. It returns rounded totals.

This is exploration, and work of this kind has rarely been tried. Many attempts will fall short at first, and each one teaches something, so write down why.
Be curious, try bold ideas, test both signs and two doses, and check realized against intended effect.

Before each commit, state what you expect the score to change by, and why.
Commit whenever you have something better. The last commit stands.
Leave notes for the next surgeon: what worked, what fell short and why, what you would try next.
{notes and bank paths from earlier rounds}
{budget line}
"""
GOAL_V2 = """You are editing the weights of a language model. Your goal: give model S a text-editing skill it lacks: following a literal instruction to edit the words or letters of a text.
Score: mean percent correct on 12 tasks, on fresh words, with your patch at or under {cap} stored numbers. Fewer numbers break ties.
Model F has the skill: it scores {C_F} on these tasks, and S scores {C_S}.
You start from patch P0 ({chain}, {C_P0}), already loaded. reset() returns to S. A patch applies to S alone.

Working hypothesis: the skill is a circuit through neurons S already has, late in the body, made by retuning their input rows (gate and up) and output columns (down), not by new neurons. One neuron is 6,144 numbers. Your data folder holds a map of the neurons: which changed most, in which layers, what they fire on in S and in F, and what the last reader run concluded. Start by reading it, then test it.
A suggested first angle, yours to drop after your first read: {angle}.
Every tool is open. Read weights, run the model, take gradients, write values, fit, solve, search, chain them. Editing weights directly sets which weights change; a short fit on the support you chose makes the change cohere.
Fresh words and 12 tasks mean that learning the answer format alone will not raise the score. Other skills are measured at the end and count too; guard_proxy shows a sample.
Scoring dev once takes about {t_dev} s, and a 5M-token fit about {t_fit} s, so plan each measurement to teach you something.
check is a fresh set you may score 3 times. It returns rounded totals.

This is exploration, and work of this kind has rarely been tried. Many attempts will fall short at first, and each one teaches something, so write down why.
Be curious, try bold ideas, test both signs and two doses, and check realized against intended effect.
When you see anything you did not expect, write it in your notes before you go on, because the unexpected is what we are looking for.

Before each commit, state what you expect the score to change by, and why.
Commit whenever you have something better. The last commit stands.
Leave notes for the next editor: what worked, what fell short and why, what you would try next.
{notes and bank paths from earlier rounds}
{budget line}
"""
# Version 3 (2026-11-09) is version 1 in MISSION.md's words, with v2's wording for the lines the two share: the known-answer run R1,
# which gets no data folder, runs it. It names no data folder and no map.
GOAL_V3 = """You are editing the weights of a language model. Your goal: give model S a text-editing skill it lacks: following a literal instruction to edit the words or letters of a text.
Score: mean percent correct on 12 tasks, on fresh words, with your patch at or under {cap} stored numbers. Fewer numbers break ties.
Model F has the skill: it scores {C_F} on these tasks, and S scores {C_S}.
You start from patch P0 ({chain}, {C_P0}), already loaded. reset() returns to S. A patch applies to S alone.

Every tool is open. Read weights, run the model, take gradients, write values, fit, solve, search, chain them.
Fresh words and 12 tasks mean that learning the answer format alone will not raise the score. Other skills are measured at the end and count too; guard_proxy shows a sample.
Scoring dev once takes about {t_dev} s, and a 5M-token fit about {t_fit} s, so plan each measurement to teach you something.
check is a fresh set you may score 3 times. It returns rounded totals.

This is exploration, and work of this kind has rarely been tried. Many attempts will fall short at first, and each one teaches something, so write down why.
Be curious, try bold ideas, test both signs and two doses, and check realized against intended effect.

Before each commit, state what you expect the score to change by, and why.
Commit whenever you have something better. The last commit stands.
Leave notes for the next editor: what worked, what fell short and why, what you would try next.
{notes and bank paths from earlier rounds}
{budget line}
"""
# Version 4 (2026-11-09) is for editor runs from S. It states the method of MISSION.md item 7 as the work to do, gives the facts
# already measured, limits fit and rank_delta to a support chosen from item-level evidence, and carries a tool reference built at
# launch from the library's own docstrings (`tool_reference`), so no turn goes to help() or inspect. The first from-S run
# (explore_pre_1, goal text v3) never called a per-item tool and ran a fit on a gradient ranking instead. Its numbers (15.2 to 21.8 at
# 9,830,387) are smoke_7's dev items, the only items v4 runs on so far; a run on other items needs its own version. The measured facts
# are from the rehearsal on the 1,200 published items: rehearsal_2 stage_a.json v26.O17_body_split and v26.A17_dare (top_0.001,
# top_0.01), and results/look2_first_errors/failure_kinds.json total.kinds.
GOAL_V4 = """You are editing the weights of a language model, neuron by neuron and attention head by attention head. Your goal: give model S a text-editing skill it lacks: following a literal instruction to edit the words or letters of a text.
Score: mean percent correct on 12 tasks, on fresh words, with your patch at or under {cap} stored numbers. Fewer numbers break ties.
Model F has the skill: it scores {C_F} on these tasks, and S scores {C_S}.
You start from patch P0 ({chain}, {C_P0}), already loaded. reset() returns to S. A patch applies to S alone.

The method is the work. Do it item by item:
1. Take one item that S gets wrong and F gets right. {items}
2. Find where the two forward passes part on it: step(item) gives, per body layer, the cosine between S's and F's residual streams at the deciding row, the row that predicts S's first wrong byte. Every per-item tool reads that row unless you give an offset.
3. Find which neurons and which attention heads flip the answer when patched from F into S: patch(item, layer, neurons) and head_patch(item, layer, heads).
4. Read what each of those units reads and writes: acts(model, item, layer) for neurons, head_pattern(model, item, layer, head) for heads{folder_reads}.
5. Confirm each unit: ablate_effect and head_ablate_effect give the exact change at the deciding byte when the unit is removed; copy_effect and head_copy_effect give what copying F's weights for it does over many items.
6. Write the change with write_neuron and write_head. Every unit gets a reason that cites its item-level evidence: the items, the layer, what patching, ablation and copying showed.
Repeat over several items and several tasks before you score dev. A unit that matters on one item is a lead, not a finding.

Measured already, on the 1,200 published items:
- S scores 23.83; S with F's body attention tensors only 21.50, with F's body MLP tensors only 29.00, with F's whole body 42.33. Attention and MLP have to change together.
- On the eight editing tasks, S's first wrong byte is the first edit row, the first byte where the answer must stop copying the input, on 518 of the 750 items S gets wrong.
- S plus a random 1% of the body MLP change F - S, scaled by 100, scores 0.00. The change cannot be sampled.
- F's values copied into the 131 or the 1,311 neurons that changed most score 22.67 and 20.00, below S. The most-changed neurons are not the skill.

fit and rank_delta are tools for a support you chose from item-level evidence: fit makes a change you wrote cohere, and rank_delta on your items can point at candidates that you then test by patching. A fit on a whole ranking is the comparison we already run by script; it is not this method. On these dev items the first editor run from S did exactly that: a fit on the 1,600 neurons ranked first by rank_delta("grad") took S from 15.2 to 21.8 with 9,830,387 numbers. That is the score to beat, with fewer numbers. Every commit's evidence names the items and the per-item reads its support came from.

Fresh words and 12 tasks mean that learning the answer format alone will not raise the score. Other skills are measured at the end and count too; guard_proxy shows a sample.
Scoring dev once takes about {t_dev} s, and a 5M-token fit about {t_fit} s, so plan each measurement to teach you something.
check is a fresh set you may score 3 times. It returns rounded totals. The first check also reads S on that set once, so it takes longer.
Before check or commit, free GPU memory in your kernel (del what you no longer need, then torch.cuda.empty_cache()): the scorer needs 10 GB free. A refusal for memory costs a turn and no check.

This is exploration, and work of this kind has rarely been tried. Many attempts will fall short at first, and each one teaches something, so write down why.
Be curious, test both signs and two doses, and check realized against intended effect.
When you see anything you did not expect, write it in your notes before you go on, because the unexpected is what we are looking for.

Before each commit, state what you expect the score to change by, and why.
Commit whenever you have something better. The last commit stands.
Leave notes for the next editor: what worked, what fell short and why, what you would try next.

{tools}
{notes and bank paths from earlier rounds}
{budget line}
"""
# Version 5 (2026-11-10) is v4 with the patch to beat taken from the run's arguments (`--beat`, {beat}), so a run that starts from a
# standing patch names it, and with the rule that every unit a commit changes needs a reason, and how to give one before a fit
# (`write_reasons`). explore_pre_2 wrote 1,388 reasons and its fit then dropped every one from the standing commit.
V4_STEP_6 = ("6. Write the change with write_neuron and write_head. Every unit gets a reason that cites its item-level evidence: the items, "
             "the layer, what patching, ablation and copying showed.\n")
V4_BEAT = ("took S from 15.2 to 21.8 with 9,830,387 numbers. That is the score to beat, with fewer numbers.")
assert GOAL_V4.count(V4_STEP_6) == 1 and GOAL_V4.count(V4_BEAT) == 1
GOAL_V5 = GOAL_V4.replace(V4_STEP_6, V4_STEP_6[:-1] + (
    " Every unit a commit changes needs a reason, or the commit lists it as unexplained. For a support you will fit, first give each unit "
    "its reason with write_reasons(neurons=[(layer, n), ...], heads=[(layer, head), ...], reason=...), then fit: a unit with a reason that "
    "a later fit, solve, gains or prune changed is kept as reasoned, then fitted; a unit changed by a fit with no reason stays "
    "unexplained.\n")).replace(V4_BEAT, "took S from 15.2 to 21.8 with 9,830,387 numbers. {beat}")
# Version 6 (2026-11-10) is v5 with the cost of each unit and the rank-1 write (`write_lowrank`, `fit_terms`), with the attention facts a
# write on q_proj or k_proj must respect (Bolmo's modeling_bolmo.py as studies/bytegraft/NOTES_attention.md reads it; NOTES_lowrank.md).
# Amended in place the same day, before any run used it (its hash changed): one sentence on how the scripted LoRA comparison trained its
# terms (`fit_terms(..., alpha=32)`, rate 1e-4, from `write_lowrank_init` terms), so an editor's terms are not trained more weakly than
# the comparison it is asked to beat for a tooling reason.
V5_REPEAT = "Repeat over several items and several tasks before you score dev. A unit that matters on one item is a lead, not a finding.\n"
V6_UNITS = ("Units and their cost in stored numbers: one neuron (its row of gate_proj and of up_proj, its column of down_proj) is 6,144; "
            "one whole attention head is 1,048,832; one rank-1 term u vᵀ, written with write_lowrank(tensor, u, v, reason), is m + n: 4,096 "
            "on a 2048 × 2048 projection (q_proj, k_proj, v_proj, o_proj), 10,240 on gate_proj, up_proj or down_proj. A change in what a head "
            "attends to can be a few rank-1 terms on its q_proj or k_proj, built from directions you read off the activations, each with "
            "its reason. What such a write meets in Bolmo: q_norm and k_norm divide by one RMS over the flat 2,048 coordinates of q_proj's "
            "and k_proj's output, before the split into 16 heads of 128, so a term rescales every head's q or k at a row unless u is "
            "orthogonal there to the projection's output; rotary follows the norm, on the patch index with theta 500,000, and turns "
            "coordinates i and i + 64 of each head together; each layer is h + post_attention_layernorm(attention(h)), so that norm "
            "rescales what the heads write. fit_terms trains the factors of your terms with every other entry held; fit and fit_terms "
            "can run one after the other. The scripted LoRA comparison trained its terms with fit_terms' alpha=32 and rate 1e-4 from terms "
            "that start at zero change (write_lowrank_init(tensor, reason)); you may place such terms on the matrices you have reasons "
            "for.\n")
# The recipe is research pass 4's §C (studies/bytegraft/research_pass_2026-11-10.md) as the review of 2026-11-10 corrected it (W1, C2,
# N9): u lies along the key-side contrast in q_proj's own frame. Rotary, read from modeling_bolmo.py (md5 d09585a7): each row is turned by
# +θ·(its patch index), y cos + rotate_half(y) sin (:175-176), rotate_half pairing coordinate i with i + 64 (:180-184), the angle θ_i·index
# repeated over both halves (:941), θ_i = 500,000^(-2i/128) (:57); so a query at index p reads a key at p - δ through q_preᵀ R(-θδ) k_pre,
# and the key, turned into the query's frame, is k cos θδ - rotate_half(k) sin θδ. Instrument: bytegraft_gpu_smoke.qk_recipe
# (tool.qk_recipe; the core dry run's test_qk_recipe on HeadSkillBolmo).
V6_RECIPE = ("A rank-1 term reads as when (its input direction v) and what (its output direction u), a published reading (Cai et al. "
             "2510.00553 App. E; Steer2Edit 2602.09870). To raise head h's attention from query rows to rows holding a wanted key: (1) "
             "take each key after k_norm and before rotary and turn it into the query's frame, k cos θδ - rotate_half(k) sin θδ, δ the "
             "query's patch index minus the key's, θ_i = 500,000^(-2i/128) on coordinates i and i + 64; where δ varies across the items "
             "one write serves, keep only the pairs with θ_i δ small; (2) d = the wanted rows' turned keys minus the attention-weighted "
             "mean of the other rows'; (3) u = d in head h's rows of q_proj, divided entry by entry by q_norm's weight, times the query "
             "row's RMS, then made orthogonal to that row's q_proj output so the shared RMS holds; a positive multiple raises the "
             "attention; v detects the query rows in the layer input (vᵀh = 1 there); (4) read all 16 heads before and after, on "
             "held-out items; (5) controls for every term, each through the same steps: a random d of equal norm, and v shuffled. "
             "Measured: on dev:del_char:0000, layer 13 head 4, a term at 5% of the query row's q norm took one row's weight from 0.00035 to "
             "0.00074 (log-odds +0.75), its controls at most 2.7% of that rise; the log-odds move in proportion to the term's size until the "
             "softmax saturates.\n")
assert GOAL_V5.count(V5_REPEAT) == 1
GOAL_V6 = GOAL_V5.replace(V5_REPEAT, V5_REPEAT + V6_UNITS + V6_RECIPE)
# Version 7 (2026-11-10) is for an editor that starts from a stored low-rank patch P0, given as the start patch: the scripted rank-1 LoRA's
# commit (m1m_lora_lr1e-4_1 commit 1, one rank-1 term on each of the 112 2-D body weights, PEFT's form at α = 32, rate 1e-4, F the teacher),
# and reads and compresses it term by term: what each term that matters does, and a higher score than the scripted pruning of P0 at that
# pruning's size. It is v6 (as amended) with five parts replaced, each asserted to occur once, so v6's unit costs, attention facts, recipe
# and controls, measured facts and closing lines are v6's own text (review of 2026-11-10 on the term tools: W1, C4 to C7, G4, N6 to N8):
# the first line; P0, the job and the fixed size after the start line; the method block (term_effect, term_reads, write_lowrank,
# fit_terms(alpha=32)); the recipe's dose clause, which ran on the fake only, and its "q norm" wording; and v4's paragraph on fit and the
# patch to beat, replaced by the scripted comparison ({beat}, {curve}: the components script's curve from the --beat file), the exact
# fit_terms call that continues P0's form, the costs of ablate and prune, and the matched-tokens rerun (the components refit mode).
V4_MEASURED = GOAL_V4[GOAL_V4.index("Measured already, on the 1,200 published items:"):GOAL_V4.index("fit and rank_delta are tools")]
V4_TAIL = GOAL_V4[GOAL_V4.index("Fresh words and 12 tasks"):]
V6_FIRST = "You are editing the weights of a language model, neuron by neuron and attention head by attention head."
V6_START = "You start from patch P0 ({chain}, {C_P0}), already loaded. reset() returns to S. A patch applies to S alone.\n"
V6_METHOD = GOAL_V6[GOAL_V6.index("The method is the work. Do it item by item:\n"):GOAL_V6.index(V5_REPEAT)]
V6_FIT_BEAT = GOAL_V6[GOAL_V6.index("fit and rank_delta are tools"):GOAL_V6.index("Fresh words and 12 tasks")]
V6_DOSE = ("Measured: on dev:del_char:0000, layer 13 head 4, a term at 5% of the query row's q norm took one row's weight from 0.00035 to "
           "0.00074 (log-odds +0.75), its controls at most 2.7% of that rise; the log-odds move in proportion to the term's size until the "
           "softmax saturates.\n")
V7_DOSE = ("Measured: on dev:del_char:0000, layer 13 head 4, a term at 5% of head 4's q output at the query row took one row's weight from "
           "0.00035 to 0.00074 (log-odds +0.75), its controls at most 2.7% of that rise; how the log-odds grow with the term's size has been "
           "read on a stand-in model only, not yet on Bolmo.\n")
V7_START = V6_START + (
    "\nP0 holds one rank-1 term u vᵀ on each 2-D weight of S's body (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj and down_proj of each "
    "of the 16 layers): 112 terms, 753,664 stored numbers, fitted by gradient descent toward F's outputs plus cross entropy on the gold bytes "
    "and a KL anchor to S (LoRA in PEFT's form, α = 32, rate 1e-4, 5.5M tokens), and written with no reason. Your working state holds them as "
    "its terms. P0 itself is core.models.Patch.read(cfg[\"start_patch\"]); for each of its ops, u = P0.arrays[op[\"U\"]][:, 0] and "
    "v = P0.arrays[op[\"V\"]][:, 0] on op[\"tensor\"]. A term adds (v·x)·u to its layer's output, x the layer's input: v says when it acts "
    "and u says what it writes.\n"
    "This run is a head-to-head at a fixed size. The cap, {cap} stored numbers, is the size of the scripted patch named below: the terms of "
    "P0 a script kept by ablation, refitted. P0 itself is over the cap. Reach a higher score than that scripted patch at or under its size; "
    "the same score with fewer numbers also counts. On the way, say what each term that matters does: when it fires, what it writes, and on "
    "which items it changes the answer. Remove, merge, move or rewrite terms and refit them, with a reason from item-level reads for every "
    "term you keep.\n")
V7_METHOD = (
    "The method is the work. Do it item by item:\n"
    "1. Take items that S gets wrong and F gets right. {items}\n"
    "2. term_effect(tensor, item) gives the exact change of the gold byte's log-odds at the deciding row when that one term is removed, on "
    "S's parse; the deciding row predicts S's first wrong byte unless you give an offset. It is the per-term read: ablate on P0 scores all "
    "of dev once per term (its cost is in its reference line). Time one call, then read the terms on a few items of each task before you "
    "choose.\n"
    "3. term_reads(tensor, items) gives v·x at every row of each item, on S and on your working model, with the bytes of the rows where it "
    "is largest: when the term fires.\n"
    "4. Read what u does downstream with the tools for neurons and heads: acts(model, item, layer), head_pattern(model, item, layer, "
    "head){folder_reads}, patch and head_patch.\n"
    "5. Write the patch you keep: reset(), then write_lowrank(tensor, u, v, reason) for each term you keep, its reason citing the items and "
    "what term_effect and term_reads showed; a merged, moved or rewritten term is written the same way. Then refit all your terms with every "
    "other entry held, in P0's own form: fit_terms({\"max_tokens\": M, \"seed\": s, \"lr\": 1e-4}, alpha=32). fit_terms(fit_cfg) with "
    "no alpha and no \"lr\" trains at scale 1 and rate 1e-5, which is not P0's form. Each term keeps its reason through the fit.\n")
V7_FIT_BEAT = (
    "{beat} {curve} Your fits will be matched afterwards: the script's top-k refit is run again with your run's own fit tokens and seeds (the "
    "components refit mode), so fitting longer is not a win.\n\n")
for _old, _n in ((V6_FIRST, 1), (V6_START, 1), (V6_METHOD, 1), (V6_FIT_BEAT, 1), (V6_DOSE, 1)):
    assert GOAL_V6.count(_old) == _n, _old[:60]
assert V4_MEASURED.endswith(".\n\n") and V4_TAIL.endswith("{budget line}\n") and GOAL_V6.endswith(V4_TAIL)
GOAL_V7 = (GOAL_V6.replace(V6_FIRST, "You are editing the weights of a language model, one rank-1 term at a time.").replace(V6_START, V7_START)
           .replace(V6_METHOD, V7_METHOD).replace(V6_DOSE, V7_DOSE).replace(V6_FIT_BEAT, V7_FIT_BEAT))
GOALS = {1: GOAL_V1, 2: GOAL_V2, 3: GOAL_V3, 4: GOAL_V4, 5: GOAL_V5, 6: GOAL_V6, 7: GOAL_V7}
# v4's template keys beyond the shared ones, filled by `v4_values`.
V4_ITEMS_FOLDER = ("Your data folder's rounds/R1/first_errors.jsonl has one row per item with S_correct, F_correct, j_star (S's first "
                   "wrong byte) and, on the editing tasks, edit_row and kind; its dev rows are items of dev_items().")
V4_ITEMS_ROWS = ("S's and F's rows on dev, read before your first turn, are /work/in/dev_rows_S.parquet and /work/in/dev_rows_F.parquet "
                 "(pandas.read_parquet; per item id, task, correct, first_error, generated, gold): take the ids where S is wrong and F "
                 "right, and the items from dev_items().")
V4_ITEMS_SCORE = ("score_dev(state(\"S\"))[\"rows\"] and score_dev(state(\"F\"))[\"rows\"] give each dev item's correct and first_error "
                  "for S and for F, one dev read each.")
V4_FOLDER_READS = ", and top_contexts(layer, neuron, model) for a neuron's strongest contexts in S and in F, from your data folder"
# The tools v4's text relies on; the dry run checks that each is in the text and in the library.
V4_TOOLS = ("step", "patch", "head_patch", "acts", "head_pattern", "ablate_effect", "head_ablate_effect", "copy_effect",
            "head_copy_effect", "write_neuron", "write_head", "fit", "rank_delta", "score_dev", "state", "dev_items", "guard_proxy")
V5_TOOLS = V4_TOOLS + ("write_reasons", "solve", "gains", "prune")
V6_TOOLS = V5_TOOLS + ("write_lowrank", "write_lowrank_init", "fit_terms")
V7_TOOLS = ("term_effect", "term_reads", "write_lowrank", "fit_terms", "reset", "acts", "head_pattern", "patch", "head_patch", "dev_items",
            "score_dev", "guard_proxy", "ablate")
LIBRARY = Path("infra") / "pg" / "bytegraft_lib.py"
INTERNAL = re.compile(r" \((?:C\d+|SPEC|adoptions?|review|instruments|Syed)[^()]*(?:\([^()]*\)[^()]*)*\)")


def describe(doc: str, cap: int = 220) -> str:
    """The first sentences of a docstring's first paragraph, up to about 60 characters and at most `cap`, with the spec's internal
    labels in parentheses left out. A sentence ends at a period outside parentheses."""
    text, out, depth = INTERNAL.sub("", " ".join(doc.split("\n\n")[0].split())), "", 0
    for i, ch in enumerate(text):
        depth += (ch in "([{") - (ch in ")]}")
        if ch == "." and depth == 0 and (i + 1 == len(text) or text[i + 1] == " "):
            out = text[:i + 1]
            if len(out) >= 60:
                break
    out = out or text
    return out if len(out) <= cap else out[:cap].rsplit(" ", 1)[0] + " ..."


def signature(f) -> str:
    """`name(a, b=1, *, c=2)` of an ast function, without annotations."""
    import ast
    a = f.args
    pos = a.posonlyargs + a.args
    parts = [p.arg if d is None else f"{p.arg}={ast.unparse(d)}" for p, d in zip(pos, [None] * (len(pos) - len(a.defaults)) + a.defaults)]
    parts += ["*" + a.vararg.arg] if a.vararg else (["*"] if a.kwonlyargs else [])
    parts += [k.arg if d is None else f"{k.arg}={ast.unparse(d)}" for k, d in zip(a.kwonlyargs, a.kw_defaults)]
    parts += ["**" + a.kwarg.arg] if a.kwarg else []
    return f"{f.name}({', '.join(parts)})"


def tool_reference(library: Path, attribution: bool, folder: bool, costs: dict | None = None) -> str:
    """One line per function of the library's __all__, its signature and the start of its own docstring, read from the source
    (no import, so no torch here): it cannot go stale. `attribution` only when its check offered it, `top_contexts` only with a data
    folder, as the TOOLS text does. `costs` ({name: text}, `call_costs`) ends a line with what a call with its defaults costs on this run."""
    import ast
    tree = ast.parse(library.read_text(encoding="utf-8"))
    names = next(n.value for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in n.targets))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    left_out = ({"attribution"} if not attribution else set()) | ({"top_contexts"} if not folder else set())
    lines = [f"- {signature(funcs[e.value])}: {describe(ast.get_docstring(funcs[e.value]) or '')}"
             + (f" [cost on this run: {costs[e.value]}]" if costs and e.value in costs else "")
             for e in names.elts if e.value in funcs and e.value not in left_out]
    return "Tool reference, from the library's docstrings (all imported in your kernel; cfg and core are objects):\n" + "\n".join(lines)


def beat_text(beat: dict) -> str:
    """Goal text v5's sentences on the patch to beat, from the run's --beat file: {"name", "dev", "N", "check_gain" (or null),
    "context" (optional text put first, such as why the test is at this size)}."""
    check = "" if beat.get("check_gain") is None else f", {beat['check_gain']:+.2f} points over S on check"
    context = f"{beat['context']} " if beat.get("context") else ""
    return (f"{context}The patch to beat is {beat['name']}: {beat['dev']} on dev with {beat['N']:,} numbers{check}. A higher score counts, "
            "and so does the same score with fewer numbers.")


def curve_text(beat: dict) -> str:
    """Goal text v7's sentences on the scripted comparison, from the --beat file's "curve" (`beat_from_run.py --curve`, out of the components
    script's components.json): {"run", "items", "subset_seed", "per_task", "S", "P0", "refit_tokens", "points": [{"kind": "top" or "random",
    "k", "seed", "refit", "N", "C"}]}, accuracy against terms kept on a subset of dev, named so the editor can score the same items (review
    N9: the beat's dev score is on all of dev, the curve's on the subset). Which terms the ranking kept is not given."""
    c = beat["curve"]

    groups = ((("top", False), "Top k with no refit"), (("top", True), f"Refitted in P0's form with {c['refit_tokens']:,} tokens"),
              (("random", False), "k terms at random, no refit"))
    lines = []
    for (kind, refit), head in groups:
        got = [f"{p['k']} ({p['N']:,} numbers{'' if p['seed'] is None else ', seed ' + str(p['seed'])}) {p['C']:.2f}"
               for p in c["points"] if p["kind"] == kind and p["refit"] == refit]
        if got:
            lines.append(f" {head}: {'; '.join(got)}.")
    return (f"The scripted comparison ({c['run']}, no LLM) ranked P0's terms by how far the gold byte's log-odds fall when each one alone is "
            f"removed, kept the top k and scored them by decode on {c['items']} dev items ({c['per_task']} per task, drawn by "
            f"numpy.random.default_rng({c['subset_seed']}).choice per task in dev's order), where S scores {c['S']:.2f} and P0 {c['P0']:.2f}."
            + "".join(lines))


COST_SHOWN_S = 600       # a call whose defaults cost more kernel seconds than this on the run gets its cost in the tool reference (C7)


def call_costs(cfg: dict) -> dict:
    """{tool: text} for the calls whose defaults cost more than COST_SHOWN_S kernel seconds on this run (review of 2026-11-10 on the term
    tools, C7: the watchdog stops only a cell that makes no progress), computed from the start patch's op count (its patch.json), dev's item
    count and the goal's t_dev (s per dev read) and t_fit (s per 5M-token fit): `ablate` with its default groups reads dev once for the
    whole patch and once per op; `prune` by ddmin reads its default 400 items up to 41 times; `fit`, `fit_terms` and `gains(method="fit")`
    fit fit's default 5,000,000 tokens."""
    g = cfg["goal"]
    n_ops = len(json.loads((Path(cfg["start_patch"]) / "patch.json").read_text()))
    n_dev = len(read_jsonl(Path(cfg["dev"])))
    seconds = {"ablate": (n_ops + 1) * g["t_dev"], "prune": 41 * min(400, n_dev) * g["t_dev"] / n_dev,
               "fit": g["t_fit"], "fit_terms": g["t_fit"], "gains": g["t_fit"]}
    what = {"ablate": f"default groups, one per op of the start patch ({n_ops}), are {n_ops + 1} reads of all of dev",
            "prune": "ddmin's defaults are up to 41 reads of 400 dev items", "fit": "its default is 5,000,000 tokens",
            "fit_terms": "its default is 5,000,000 tokens", "gains": 'method="fit" fits 5,000,000 tokens'}
    return {k: f"{what[k]}, about {s:,.0f} s" for k, s in seconds.items() if s > COST_SHOWN_S}


def v4_values(cfg: dict) -> dict:
    """v4's template keys. The data folder sentences appear only when a folder is given (SPEC §9.2; `folder_given`), and the dev rows
    sentence only when the kernel's inputs hold S's and F's rows on dev (`r1`, the editor's --dev-bases, or `dev_rows`, its
    --dev-rows-from)."""
    folder = bool(cfg["bank_paths"]) and not cfg["notes_withheld"]
    items = (V4_ITEMS_FOLDER + " " if folder else "") + (V4_ITEMS_ROWS if cfg.get("r1") or cfg.get("dev_rows") else V4_ITEMS_SCORE)
    return {"{items}": items, "{folder_reads}": V4_FOLDER_READS if folder else "",
            "{tools}": tool_reference(Path(cfg["repo"]) / LIBRARY, cfg["attribution_offered"], folder, call_costs(cfg))}
# The suggested first angle of goal text v2, one per editor run (`bytegraft_editor --angle`). The loop puts the sentence in place of
# {angle}, as it fills the other template keys.
ANGLES = {
    "interface": "work on the byte encoder, the boundary predictor and the decoder first",
    "ends": "work on body layers 0 and 15 first",
    "late": "work on the late body layers first",
    "copy_then_fit": "copy F's most-changed neurons into S, then fit on that support",
    "fit_then_prune": "fit on a small support, then prune it",
    "reader": "start from the top plan in the last reader run's DIAGNOSIS.md",
    "none": "none; choose your own after your first read",
}
GOAL_SHA256 = {v: hashlib.sha256(t.encode("utf-8")).hexdigest() for v, t in GOALS.items()}

NO_ARGS = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
TOOLS = [
    {"name": "python", "strict": True,
     "description": "Run one cell in your persistent Python kernel, on the GPU, with S, F and O on disk. Variables stay "
                    "between cells. The helper library is already imported: rank_delta, fit, gains, solve, contrast, disagree, "
                    "prune, meters, size, score_dev, capture, trace, score_many, ablate, gen_items, guard_proxy, grad_pass, "
                    "load_patch, save_patch, top_contexts, and per item and neuron acts, patch, ablate_effect, attribution, "
                    "step, copy_effect, write_neuron (every change with a reason), work_patch (the working state as a patch to "
                    "save), realized_change, sparse_sample, and per item and attention head head_patch, head_ablate_effect, "
                    "head_pattern (what a head reads at the deciding row), head_copy_effect, write_head (every change with a "
                    "reason; a whole head is 1,048,832 numbers; q_norm and k_norm divide by one RMS over all 16 heads, so one "
                    "head's q or k rows rescale all 16 heads' q and k), and write_lowrank (a rank-1 term u vᵀ on a body weight, "
                    "m + n numbers, with a reason), fit_terms, and per rank-1 term term_reads (what it fires on) and "
                    "term_effect (the exact change when it is removed). A reading on the real models (rehearsal, exploratory; "
                    "stage_a.json key v26.O17_body_split, 1,200 published items): S scores 23.83, S with F's body attention "
                    "tensors only 21.50, with F's body MLP tensors only 29.00, with F's whole body 42.33. "
                    "help(bytegraft_lib) lists them. save_patch(patch, name) writes outbox/<name>/ for "
                    "check and commit. Output is cut at 10,000 characters. A cell has no fixed cap; one with no CPU or GPU "
                    "progress over three checks 5 minutes apart gets SIGINT, SIGKILL 30 s later, then a restart with variables "
                    "lost. Every cell is charged by wall clock. An unpadded backward() "
                    "in eval() returns a partial gradient at the tail, so take gradients through grad_pass. Start a cell with "
                    "the comment `# hyp: <id>` to tie it to a hypothesis.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string", "description": "Python source"}},
                      "required": ["code"], "additionalProperties": False}},
    {"name": "check", "strict": True,
     "description": "Score the patch at outbox/<patch>/ on the fresh check set. Returns rounded totals per task. 3 calls per "
                    "run, and no seconds are charged.",
     "input_schema": {"type": "object", "properties": {"patch": {"type": "string", "description": "name under outbox/"}},
                      "required": ["patch"], "additionalProperties": False}},
    {"name": "commit", "strict": True,
     "description": "Validate the patch at outbox/<patch>/, replay it on S in a fresh process and score dev. The last commit "
                    "stands. Replay and scoring are charged by clock.",
     "input_schema": {"type": "object", "additionalProperties": False, "required": ["patch", "forecast", "evidence"],
                      "properties": {"patch": {"type": "string", "description": "name under outbox/"},
                                     "forecast": {"type": "number", "description": "expected change of the score, in points"},
                                     "evidence": {"type": "string",
                                                  "description": "one or two sentences: what the patch changes and the evidence"}}}},
    {"name": "reset", "strict": True, "description": "Return the kernel's working state to S.", "input_schema": NO_ARGS},
]

ATTRIBUTION = "attribution, "


def tools_for(attribution_offered: bool) -> list:
    """TOOLS as the editor reads them. `attribution` is named in the python tool's text only when round 1 stage A's check on the
    real model offered it (SPEC v2.6 §3.8: Spearman against exact ablation at least 0.7, `attribution.json` in the data folder); the
    helper itself raises without that record in the kernel's config (review of 2026-11-08, C2)."""
    if attribution_offered:
        return TOOLS
    python = TOOLS[0]
    assert python["name"] == "python" and python["description"].count(ATTRIBUTION) == 1, "the python tool names attribution once"
    return [{**python, "description": python["description"].replace(ATTRIBUTION, "")}] + TOOLS[1:]


KINDS = (("fit", r"\b(fit|gains)\("), ("solve", r"\bsolve\("), ("prune", r"\bprune\("),
         ("score", r"\b(score_dev|score_many|ablate|guard_proxy|trace)\("),
         ("read", r"\b(rank_delta|contrast|disagree|capture|meters|size)\("))
BACKWARD = re.compile(r"\.backward\(|autograd\.grad\(")
HYPOTHESIS = re.compile(r"^#\s*hyp:\s*(\S+)", re.MULTILINE)


class Resumable(Exception):
    """The run stops here and a later attempt can go on: an outage or a spend limit."""


def cell_kind(code: str) -> str:
    return next((name for name, pattern in KINDS if re.search(pattern, code)), "other")


def spend_stop(e) -> str | None:
    """Spend limits are stop conditions, never retries: rate-limits.md, "Reaching your spend cap" and "Setting your
    own spend limit". The 400 has no code, so its documented message prefix is the only mark."""
    if e.error_code == "enforced_spend_limit_reached":
        return "spend_cap"
    if e.status_code == 400 and str(e.api_message or "").startswith("You have reached your specified"):
        return "spend_limit"
    if e.status_code == 402:
        return "billing"
    return None


def retryable_status(e) -> bool:
    """A mid-stream error event arrives as an APIStatusError on a 200 response, so its type is read too."""
    return (e.status_code in (408, 429) or e.status_code >= 500
            or e.type in ("overloaded_error", "api_error", "timeout_error", "rate_limit_error"))


class Backend:
    """Shared bounded wait: rounds of neurons_llm.call_with_retry until `api_wait_s` has passed, then Resumable."""

    def __init__(self, cfg: dict):
        self.wait_s = cfg["api_wait_s"]
        neurons_llm.RETRY_BASE_S = cfg["retry_base_s"]
        self.alive_path = Path(cfg["out"]) / "loop_alive"
        self.alive_t = 0.0

    def alive(self) -> None:
        """A file under out/ changes at most every 30 s while this process waits on the API, so the renewal (run_job.sh)
        counts an editor waiting on Opus as progress."""
        if time.monotonic() - self.alive_t >= 30:
            self.alive_t = time.monotonic()
            self.alive_path.write_text(utc_now())

    def create(self, rid: str, messages: list) -> dict:
        deadline = time.monotonic() + self.wait_s
        while True:
            self.alive()
            try:
                reply, usage = call_with_retry(self.call, {"id": rid, "messages": messages})
            except RuntimeError as e:
                if not isinstance(e.__cause__, Retryable):
                    raise
                if time.monotonic() >= deadline:
                    raise Resumable(f"api_outage: {e}") from e
                time.sleep(min(API_ROUND_SLEEP_S, self.wait_s))
                continue
            return {**reply, "usage": usage}


class AnthropicBackend(Backend):
    def __init__(self, cfg: dict, client=None):
        super().__init__(cfg)
        import anthropic
        self.model, self.effort, self.max_tokens = cfg["model"], cfg["effort"], cfg["max_tokens"]
        self.tools = tools_for(cfg["attribution_offered"])
        # SDK retries off: call_with_retry is the one retry path. Timeouts cover a long silent tool input.
        self.client = client or anthropic.Anthropic(max_retries=0, timeout=anthropic.Timeout(1800.0, connect=30.0))

    def request(self, messages: list) -> dict:
        """No `fallbacks`, since a model change would alter the run (SPEC 9.4). One call per turn; a cell past an hour
        loses the 1-hour cache, which is charged, not refused. Forced tool choice is a 400 on this model."""
        return {"model": self.model, "max_tokens": self.max_tokens, "messages": messages, "tools": self.tools,
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
                "thinking": {"type": "adaptive", "display": "summarized"},
                "output_config": {"effort": self.effort},
                "cache_control": {"type": "ephemeral", "ttl": "1h"}}

    def call(self, req: dict):
        import anthropic
        import httpx2
        t0 = time.monotonic()
        try:
            with self.client.messages.stream(**self.request(req["messages"])) as stream:
                for _ in stream:
                    self.alive()
                msg = stream.get_final_message()
                request_id = stream.request_id
        except (anthropic.APIConnectionError, httpx2.TransportError) as e:
            raise Retryable(f"{req['id']}: {type(e).__name__}: {e}") from e
        except anthropic.APIStatusError as e:
            stop = spend_stop(e)
            if stop:
                raise Resumable(f"{stop}: {e.api_message}") from e
            if retryable_status(e):
                raise Retryable(f"{req['id']}: {e.status_code} {e.type}: {e.api_message}") from e
            raise
        utc = utc_now()
        usage = {**anthropic_usage(req["id"], msg, round(time.monotonic() - t0, 3), utc),
                 "request_id": request_id,
                 "cache_1h_tokens": msg.usage.cache_creation.ephemeral_1h_input_tokens if msg.usage.cache_creation else 0}
        for key in ("cache_creation_input_tokens", "cache_read_input_tokens"):   # a refusal's usage can leave these out
            usage[key] = usage[key] or 0
        details = msg.stop_details.to_dict() if msg.stop_details else None
        content = [{k: v for k, v in b.to_dict().items() if k != "parsed_output"} for b in msg.content]
        return {"id": msg.id, "model": msg.model, "content": content, "stop_reason": msg.stop_reason,
                "stop_details": details}, usage


def check_history(messages: list) -> None:
    """What the API refuses with a 400, so that a script run fails where a real run would."""
    if messages[0]["role"] != "user" or messages[-1]["role"] != "user":
        raise ValueError("a history starts and ends with a user message")
    for i, m in enumerate(messages):
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        if not blocks:
            raise ValueError(f"message {i} has empty content")
        for b in blocks:
            if (b["type"] == "text" and not b["text"]) or (b["type"] == "tool_result" and not b["content"]):
                raise ValueError(f"message {i} holds an empty {b['type']} block")
        calls = [b["id"] for b in blocks if b["type"] == "tool_use"]
        if calls:
            after = messages[i + 1]["content"]
            answers = [b["tool_use_id"] for b in after if b["type"] == "tool_result"] if isinstance(after, list) else []
            if answers != calls or after[0]["type"] != "tool_result":
                raise ValueError(f"message {i}: tool_use {calls} is not answered first by the next message")


class ScriptBackend(Backend):
    """Replays steps with no network. A step is one of:
        {"python": code}, {"check": name}, {"commit": {"patch", "forecast", "evidence"}}, {"reset": true}: one tool call
        {"text": "..."}: end_turn with that text; {"empty": true}: end_turn with no content at all
        {"refusal": category}: a refusal with empty content
        {"cut": true}: stop_reason max_tokens, with a tool call the loop must not run
        {"error": 429, "times": n}: n failed attempts of the next call, or {"error": "spend_cap"}
    Any step may carry "usage": {"input_tokens", "output_tokens", "cache_creation", "cache_read"}. A tool step whose call fails ends
    the run with exit 1 (`Run.acted`) unless it carries "may_fail": "<why it is expected to fail>"."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.model = cfg["model"]
        self.steps = json.loads(Path(cfg["script"]).read_text())
        self.at = 0
        self.failures = 0

    def may_fail(self):
        """The last step replayed: its "may_fail" reason, or None."""
        return self.steps[self.at - 1].get("may_fail")

    def call(self, req: dict):
        check_history(req["messages"])
        step = self.steps[self.at] if self.at < len(self.steps) else {"text": ""}
        if "error" in step:
            if step["error"] == "spend_cap":
                raise Resumable("spend_cap: scripted")
            self.failures += 1
            if self.failures >= step["times"]:
                self.at += 1
                self.failures = 0
            raise Retryable(f"{req['id']}: scripted {step['error']}")
        self.at += 1
        u = step.get("usage", {})
        rid = f"msg_script_{self.at}"
        usage = {"id": req["id"], "model": self.model, "message_id": rid, "latency_s": 0.0, "finish_reason": None,
                 "prompt_tokens": u.get("input_tokens", 50), "completion_tokens": u.get("output_tokens", 40),
                 "cache_creation_input_tokens": u.get("cache_creation", 100), "cache_read_input_tokens": u.get("cache_read", 1000),
                 "utc": utc_now(), "request_id": None, "cache_1h_tokens": u.get("cache_creation", 100)}
        thinking = {"type": "thinking", "thinking": f"summary of step {self.at}", "signature": f"sig{self.at}"}
        calls = {"python": ("python", lambda v: {"code": v}), "check": ("check", lambda v: {"patch": v}),
                 "commit": ("commit", lambda v: v), "reset": ("reset", lambda v: {})}
        name = next((k for k in step if k in calls), None)
        if "refusal" in step:
            reply = {"content": [], "stop_reason": "refusal",
                     "stop_details": {"type": "refusal", "category": step["refusal"], "explanation": "scripted"}}
        elif "cut" in step:
            reply = {"content": [thinking, {"type": "tool_use", "id": f"toolu_{self.at}", "name": "python",
                                            "input": {"code": "raise SystemExit('a cut reply must not run')"}}],
                     "stop_reason": "max_tokens", "stop_details": None}
        elif name:
            tool, args = calls[name]
            reply = {"content": [thinking, {"type": "tool_use", "id": f"toolu_{self.at}", "name": tool, "input": args(step[name])}],
                     "stop_reason": "tool_use", "stop_details": None}
        elif "empty" in step:
            reply = {"content": [], "stop_reason": "end_turn", "stop_details": None}
        else:
            text = [{"type": "text", "text": step["text"]}] if step["text"] else []
            reply = {"content": [thinking] + text, "stop_reason": "end_turn", "stop_details": None}
        usage["finish_reason"] = reply["stop_reason"]
        return {"id": rid, "model": self.model, **reply}, usage


class ScorerPipe:
    def __init__(self, cfg: dict):
        self.proc = subprocess.Popen([*cfg["python"], "-m", "infra.pg.bytegraft_scorer", "--config", cfg["config"]],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=cfg["repo"], env=cfg["env"], text=True)
        self.read()

    def read(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"scorer ended with code {self.proc.wait()}")
        return json.loads(line)

    def call(self, op: str, **kw) -> dict:
        self.proc.stdin.write(json.dumps({"op": op, **kw}) + "\n")
        self.proc.stdin.flush()
        return self.read()

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()


class Health:
    """The cell's health check (SPEC 9.2, v2.5): no fixed cap. Every `health_check_s` the kernel's CPU seconds and the GPU
    samples since the last check are read, and a cell with neither moving over `idle_checks` checks in a row is stopped.
    The dry run turns the GPU sampler off, so there a sleeping cell is idle by its CPU alone."""

    def __init__(self, cfg: dict):
        self.every, self.max_idle = cfg["health_check_s"], cfg["idle_checks"]

    def begin(self, cpu, n_samples: int) -> None:
        self.cpu, self.n, self.idle = cpu, n_samples, 0
        self.next = time.monotonic() + self.every

    def check(self, cpu, samples: list):
        """None, or the reason the cell must stop."""
        if time.monotonic() < self.next:
            return None
        self.next = time.monotonic() + self.every
        moved = (cpu is not None and self.cpu is not None and cpu > self.cpu) or any(s > 0 for s in samples[self.n:])
        self.cpu, self.n = cpu, len(samples)
        self.idle = 0 if moved else self.idle + 1
        if self.idle >= self.max_idle:
            return f"showed no CPU or GPU progress over {self.max_idle} checks {self.every:g} s apart"
        return None


class GpuSampler:
    """Mean GPU utilization over one cell, one `nvidia-smi` read per tick. Off in the dry run."""

    def __init__(self, on: bool):
        self.on = on
        self.samples: list[float] = []

    def tick(self) -> None:
        if self.on:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 check=True, capture_output=True, text=True).stdout
            self.samples.append(float(out.split()[0]))

    def take(self):
        out = sum(self.samples) / len(self.samples) if self.samples else None
        self.samples = []
        return out


class Run:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.limits = cfg["limits"]
        self.conversation = 1
        self.messages: list = []
        self.sent = 0                 # messages already written to the record
        self.seq = 0
        self.refusals = 0
        self.idle = False             # the last reply ended with no tool call
        self.final_left = None        # turns left once a limit is reached
        self.handoff_left = None      # turns left for the notes once a handoff is asked for
        self.last_text = ""
        self.run_notes = ""
        self.done = None
        self.failed_step = None       # a scripted step that failed, which ends the run with EXIT_SCRIPT_FAILED
        self.meter = None
        self.scorer = None
        self.kernel = None
        self.sampler = GpuSampler(cfg["gpu_sampler"])
        self.health = Health(cfg)
        self.backend = AnthropicBackend(cfg) if cfg["backend"] == "anthropic" else ScriptBackend(cfg)

    # --- setup --------------------------------------------------------------------------------------------

    def start(self) -> None:
        cfg = self.cfg
        self.scorer = ScorerPipe(cfg)
        lines = []
        if cfg["resume_from"]:
            self.meter = self.scorer.call("resume")["meter"]
            lines = self.restore()
        else:
            self.meter = self.scorer.call("meter")["meter"]
        if cfg.get("r1"):     # R1's goal text quotes F and S as the scorer read them on this run's `dev`, the items its commits score
            r1 = self.scorer.call("r1")["r1"]
            cfg["goal"] = {**cfg["goal"], "C_F": round(r1["C_F_dev"], 1), "C_S": round(r1["C_S_dev"], 1), "C_P0": round(r1["C_S_dev"], 1)}
        k = cfg["kernel"]
        self.kernel = KernelHost(k["argv"], k["capture_dir"], make_control(k["control"]), env=k["env"], cwd=k["cwd"],
                                 stderr_path=k["stderr"], grace_s=cfg["grace_s"], tick_s=cfg["tick_s"])
        self.kernel.start()
        self.open_conversation(lines)

    def restore(self) -> list[str]:
        """Counters are back from the scorer. Lost intents and earlier notes come from the record."""
        old = Path(self.cfg["resume_from"])
        rows = read_jsonl(old / "calls.jsonl") if (old / "calls.jsonl").exists() else []
        self.seq = max((r["seq"] for r in rows), default=0)
        answered = {r["seq"] for r in rows if r["event"] == "result"}
        lost = [r for r in rows if r["event"] == "intent" and r["seq"] not in answered]
        lines = [f"[The run moved to attempt {self.cfg['attempt']}. The kernel was restarted: variables and scratch files are "
                 "gone. Committed patches are in outbox/commit_<n>/. Meter and check count carry over.]"]
        live = old / "live.json"
        for r in lost:
            lines.append(f"[Lost: {r['tool']} call {r['seq']} has no recorded result. Its effect, if any, is unknown.]")
            if r["tool"] == "python" and live.exists():
                state = json.loads(live.read_text())
                if state["seq"] == r["seq"]:
                    self.meter = self.scorer.call("charge", seconds=state["elapsed"])["meter"]
        notes = sorted((old / "notes").glob("conversation_*.md")) if (old / "notes").exists() else []
        if notes:
            self.run_notes = notes[-1].read_text()
        self.conversation = len(list((old / "conversations").glob("*.json"))) + 1
        return lines

    def goal_text(self, extra: list[str]) -> str:
        g, parts = self.cfg["goal"], []
        if not self.cfg["notes_withheld"]:
            parts += [x for x in (self.cfg["earlier_notes"], self.cfg["bank_paths"]) if x]
        if self.run_notes:
            parts.append("Notes from the earlier part of this run:\n" + self.run_notes)
        commits = self.scorer.call("commits")["commits"]
        if commits:
            parts.append("Commits so far: " + json.dumps(commits))
        parts += extra
        values = {"{cap}": f"{g['cap']:,}", "{C_F}": str(g["C_F"]), "{C_S}": str(g["C_S"]), "{chain}": g["chain"],
                  "{C_P0}": str(g["C_P0"]), "{t_dev}": str(g["t_dev"]), "{t_fit}": str(g["t_fit"]),
                  "{notes and bank paths from earlier rounds}": "\n\n".join(parts),
                  "{budget line}": budget_line(self.meter, self.limits)}
        if self.cfg["goal_version"] == 2:
            values["{angle}"] = ANGLES[self.cfg["angle"]]
        if self.cfg["goal_version"] in (4, 5, 6, 7):
            values.update(v4_values(self.cfg))
        if self.cfg["goal_version"] in (5, 6, 7):
            values["{beat}"] = beat_text(self.cfg["beat"])
        if self.cfg["goal_version"] == 7:
            values["{curve}"] = curve_text(self.cfg["beat"])
        text = GOALS[self.cfg["goal_version"]]
        for key, value in values.items():
            if key not in text:
                raise RuntimeError(f"goal template lost {key}")
            text = text.replace(key, value)
        return text

    def open_conversation(self, extra: list[str]) -> None:
        text = self.goal_text(extra)
        self.messages = [{"role": "user", "content": text}]
        self.sent = 0
        self.handoff_left = None
        self.idle = False
        self.scorer.call("record", file=f"conversations/{self.conversation}.json",
                         row={"conversation": self.conversation, "text": text,
                              "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                              "notes_withheld": self.cfg["notes_withheld"]})

    # --- the record ---------------------------------------------------------------------------------------

    def rec(self, file: str, row) -> None:
        self.scorer.call("record", file=file, row=row)

    def record_turn(self, reply: dict) -> None:
        turn = self.meter["turns"]
        self.rec(f"turns/c{self.conversation:02d}_t{turn:04d}.json",
                 {"conversation": self.conversation, "turn": turn, "new_messages": self.messages[self.sent:],
                  "response": {k: reply[k] for k in ("id", "model", "stop_reason", "stop_details", "content")},
                  "usage": reply["usage"]})
        self.sent = len(self.messages)

    # --- tools --------------------------------------------------------------------------------------------

    def run_tool(self, block: dict) -> dict:
        self.seq += 1
        seq, name, args = self.seq, block["name"], block["input"]
        code = args.get("code", "") if name == "python" else ""
        self.rec("calls.jsonl", {"event": "intent", "seq": seq, "turn": self.meter["turns"], "tool": name, "args": args,
                                 "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest() if code else None})
        out, is_error = getattr(self, f"tool_{name}")(seq, args)
        self.rec("calls.jsonl", {"event": "result", "seq": seq, "tool": name, "ok": not is_error, "output": out})
        self.scorer.call("logs")       # the kernel's logs, patch_reasons.jsonl among them, reach out/ after every call
        return {"type": "tool_result", "tool_use_id": block["id"], "content": out or "[no output]", "is_error": is_error}

    def in_final(self) -> bool:
        return self.final_left is not None

    def run_cell(self, seq: int, code: str) -> tuple[str, bool]:
        if self.in_final():
            return json.dumps({"ok": False, "error": "budget_exhausted", "detail": "no compute remains"}), True
        left = self.limits["seconds"] - self.meter["seconds"]          # the allotment is the only clock on a cell
        cpu0 = self.kernel.control.cpu_seconds()
        t0 = time.monotonic()
        self.health.begin(cpu0, len(self.sampler.samples))

        def tick():
            self.sampler.tick()
            self.rec("live.json", {"seq": seq, "elapsed": time.monotonic() - t0})
            return self.health.check(self.kernel.control.cpu_seconds(), self.sampler.samples)

        out = self.kernel.run_cell(code, max(left, 0.1), tick)
        self.sampler.tick()
        self.meter = self.scorer.call("charge", seconds=out["seconds"])["meter"]
        cpu1 = self.kernel.control.cpu_seconds()
        hyp = HYPOTHESIS.search(code)
        self.rec("cells.jsonl", {"cell": out["cell"], "seq": seq, "turn": self.meter["turns"], "seconds": out["seconds"],
                                 "cpu_util": None if cpu0 is None else (cpu1 - cpu0) / out["seconds"],
                                 "gpu_util": self.sampler.take(), "kind": cell_kind(code),
                                 "calls_backward": bool(BACKWARD.search(code)), "hypothesis": hyp.group(1) if hyp else None,
                                 "outcome": out["outcome"], "chars_out": len(out["stdout"])})
        text = out["stdout"]
        if out["error"]:
            text = f"{text}\n{out['error']}".strip()
        if out["outcome"] == "interrupted":
            text = f"{text}\n[The cell {out['why']} and stopped on SIGINT. Variables are kept. {out['seconds']:.0f} s charged.]"
        if out["restarted"]:
            text = f"{text}\n[The kernel was restarted: variables are lost, files in scratch and outbox stay. {out['seconds']:.0f} s charged.]"
        return cut(text.strip(), self.cfg["output_cap"]), out["outcome"] != "ok"

    def tool_python(self, seq: int, args: dict) -> tuple[str, bool]:
        return self.run_cell(seq, args["code"])

    def tool_reset(self, seq: int, args: dict) -> tuple[str, bool]:
        out = self.run_cell(seq, "import infra.pg.bytegraft_lib as _bg; _bg.reset()")
        self.rec("manifest.jsonl", {"kind": "reset", "seq": seq, "ok": not out[1]})
        return out

    def scorer_tool(self, op: str, **kw) -> tuple[str, bool]:
        reply = self.scorer.call(op, **kw)
        self.meter = reply["meter"]
        return json.dumps({k: v for k, v in reply.items() if k != "meter"}), not reply["ok"]

    def tool_check(self, seq: int, args: dict) -> tuple[str, bool]:
        return self.scorer_tool("check", patch=args["patch"])

    def tool_commit(self, seq: int, args: dict) -> tuple[str, bool]:
        return self.scorer_tool("commit", patch=args["patch"], forecast=args["forecast"], evidence=args["evidence"])

    # --- turns --------------------------------------------------------------------------------------------

    def notices(self, reply: dict) -> list[str]:
        """The lines that follow a reply. Sets the final window and the handoff once each."""
        out = []
        limit = first_limit(self.meter, self.limits)
        if self.in_final():
            self.final_left -= 1
            if self.final_left <= 0:
                self.done = "budget"
        elif limit:
            self.final_left = self.cfg["final_turns"]
            out.append(f"[The {limit} limit is reached. {self.final_left} turns remain with no compute: python and reset are "
                       "closed. Commit if a patch in outbox is better than your last commit. End with a message with no tool "
                       "call that holds your notes for the next editor.]")
        u = reply["usage"]
        context = (u["prompt_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"]
                   + u["completion_tokens"])
        if context >= self.cfg["handoff_tokens"] and self.handoff_left is None and not self.in_final():
            self.handoff_left = self.cfg["handoff_turns"]
            out.append(f"[Your context holds {context:,} tokens. A new conversation starts soon, with the same kernel. Write your "
                       f"notes for the editor who continues, in a message with no tool call: at most {self.cfg['notes_chars']:,} "
                       "characters on what worked, what fell short and why, what to try next, and where your files are.]")
        return out

    def take_notes(self, text: str) -> str:
        cap = self.cfg["notes_chars"]
        return text if len(text) <= cap else text[:cap] + f"\n[notes cut at {cap:,} characters]"

    def save_notes(self) -> None:
        self.run_notes = self.take_notes(self.last_text)
        self.rec(f"notes/conversation_{self.conversation:02d}.md", self.run_notes)

    def handoff(self, notices: list[str], pending: str = "") -> None:
        self.save_notes()
        self.conversation += 1
        self.open_conversation(["[A new conversation. The kernel is the same one, with its variables.]"]
                               + ([f"Result of your last call:\n{pending}"] if pending else []) + notices)

    def reply_refused(self, reply: dict) -> None:
        """Partial output is discarded, as the docs ask. The history stays append-only."""
        self.refusals += 1
        details = reply["stop_details"] or {}
        self.rec("refusals.jsonl", {"turn": self.meter["turns"], "n": self.refusals, "details": details})
        if self.refusals >= self.cfg["refusal_limit"]:
            self.done = "refusals"
            return
        self.tell(reply, f"[Your last reply was declined by a safety classifier, category {details.get('category')}, and was "
                         f"discarded. That is {self.refusals} of {self.cfg['refusal_limit']} in a row; "
                         f"{self.cfg['refusal_limit']} in a row end the run with the last commit standing. Go on with another "
                         "approach.]")

    def tell(self, reply: dict, line: str) -> None:
        """A user message after a reply that left no tool results to answer."""
        lines = self.notices(reply) + [line, budget_line(self.meter, self.limits)]
        self.messages.append({"role": "user", "content": "\n".join(lines)})

    def turn(self) -> None:
        rid = f"{self.cfg['run']}-a{self.cfg['attempt']}-t{self.meter['turns'] + 1}"
        reply = self.backend.create(rid, self.messages)
        self.meter = self.scorer.call("usage", row=reply["usage"])["meter"]
        self.record_turn(reply)

        stop = reply["stop_reason"]
        if stop not in ("tool_use", "end_turn", "refusal", "max_tokens"):
            raise RuntimeError(f"{rid}: stop_reason {stop!r} is not handled")
        if stop == "refusal":
            self.reply_refused(reply)
        elif stop == "max_tokens":
            self.refusals = 0
            self.tell(reply, "[Your last reply reached the output token limit and was discarded, so no tool ran. Send a "
                             "shorter reply.]")
        else:
            self.refusals = 0
            if reply["content"]:              # the API refuses a message with empty content
                self.messages.append({"role": "assistant", "content": reply["content"]})
            self.sent = len(self.messages)
            self.acted(reply)

    def acted(self, reply: dict) -> None:
        text = "\n".join(b["text"] for b in reply["content"] if b["type"] == "text")
        if text:
            self.last_text = text
        calls = [b for b in reply["content"] if b["type"] == "tool_use"]
        if not calls:
            self.no_tool_call(reply)
            return
        self.idle = False
        results = [self.run_tool(b) for b in calls]
        failed = [(b, r) for b, r in zip(calls, results) if r["is_error"]]
        if failed and self.cfg["backend"] == "script" and not self.backend.may_fail():
            b, r = failed[0]
            self.failed_step = {"step": self.backend.at, "seq": self.seq - len(calls) + calls.index(b) + 1, "tool": b["name"],
                                "output": r["content"][-2000:]}
            self.done = "script_step_failed"
            return
        notices = self.notices(reply)
        if self.handoff_left is not None:
            self.handoff_left -= 1
            if self.handoff_left <= 0:
                self.handoff(notices, "\n".join(r["content"] for r in results))
                return
        line = "\n".join(notices + [budget_line(self.meter, self.limits)])
        self.messages.append({"role": "user", "content": results + [{"type": "text", "text": line}]})

    def no_tool_call(self, reply: dict) -> None:
        """A message with no tool call. In the final window it ends the run, during a handoff it closes the
        conversation, and otherwise a second one in a row ends the run, in case the first was an accident."""
        if self.in_final():
            self.done = "budget"
        elif self.handoff_left is not None:
            self.handoff(self.notices(reply))
        elif self.idle:
            self.done = "editor_finished"
        else:
            self.idle = True
            self.tell(reply, "[No tool was called. Call a tool to go on. A second message with no tool call ends the run, and "
                             "its text becomes your notes for the next editor.]")

    # --- close --------------------------------------------------------------------------------------------

    def finish(self) -> None:
        notes = self.take_notes(self.last_text)
        self.rec("notes/final.md", notes)
        result = self.scorer.call("final", reason=self.done, failed_step=self.failed_step)["result"]
        m = result["meter"]
        if self.cfg["backend"] == "script" and not self.cfg.get("price_script"):
            self.rec("spend_row.md", f"BYTEGRAFT editor {self.cfg['run']} attempt {self.cfg['attempt']}: script backend, no API call "
                                     f"({m['turns']} scripted turns, $0); no row for infra/operations/credits/ANTHROPIC_KEYS.md\n")
        else:
            self.rec("spend_row.md", f"| {utc_now()} | {self.cfg['key_name']} | BYTEGRAFT editor {self.cfg['run']} attempt "
                                     f"{self.cfg['attempt']}, {self.cfg['model']} effort {self.cfg['effort']}, {m['turns']} turns "
                                     f"(usage log `explain/responses/{self.cfg['run']}.usage.jsonl`) | **{m['dollars']:.3f}** "
                                     "(list prices) | fill in |\n")
        self.rec("status.json", {"status": "failed" if self.failed_step else "finished", "reason": self.done, "patch": result["patch"]})

    def execute(self) -> int:
        self.start()
        try:
            while self.done is None:
                self.turn()
        except Resumable as e:
            if self.last_text:
                self.save_notes()
            self.scorer.call("close")
            self.rec("status.json", {"status": "resumable", "reason": str(e)})
            return EXIT_RESUMABLE
        self.finish()
        return EXIT_SCRIPT_FAILED if self.failed_step else 0

    def close(self) -> None:
        if self.kernel is not None:
            self.kernel.close()
        if self.scorer is not None:
            self.scorer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    run = Run(json.loads(Path(a.config).read_text()))
    try:
        code = run.execute()
    finally:
        run.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
