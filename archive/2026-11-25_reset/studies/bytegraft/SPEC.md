# BYTEGRAFT — program spec (DRAFT v2.7, not pre-registered)

Read `MISSION.md` first. Its words table governs this file. v2.6 writes in the decisions of `adoptions_2026-11-08.md`, the openings of `openings_2026-11-08.md`, the instrument fix of `instruments_2026-11-08.md` and the research pass `research_pass_2026-11-08.md` (§1.1, C26 to C39). v2.7 writes in the review `review_2026-11-08_instruments.md` and the stage A code at commit `b217c9cd3` (§1.1, C40 to C46).

## Labels used in this document

Each label is defined here once and used only after this section. Code identifiers, file names, S3 paths, metrics keys and git tags keep their names and appear in backticks; the plain words beside a backticked name say what the thing is.

**Models, parts and weights**

| label | what it is | unit or range |
|---|---|---|
| S | the recipient: `allenai/Bolmo-1B-Stage1`, a byte-level language model that lacks the skill | one model, pins in §3.1 |
| F | the donor: `allenai/Bolmo-1B`, which is S after a second training stage and has the skill | one model, pins in §3.1 |
| O | the token-level model `allenai/OLMo-2-0425-1B`; S's body equals O's by hash | one model, pins in §3.1 |
| θ | any model state that is scored, usually S with a patch applied | one set of weights |
| body | the 16-layer transformer stack between Bolmo's local encoder and local decoder | 176 tensors |
| encoder, decoder, head, predictor | the other four parts of a Bolmo model: the local byte encoder, the local byte decoder, `lm_head` with `model.norm`, and the boundary predictor | one part each |
| H, I | the hidden width and the MLP width of the 1B body | 2,048 and 8,192 |
| neuron | one MLP unit of the body: its gate-projection row, its up-projection row and its down-projection column | 3H = 6,144 numbers; 131,072 neurons in the body |
| input rows, output columns | a neuron's gate-projection and up-projection rows, which read the residual stream into the neuron, and its down-projection column, which writes the neuron's output back | 2H and H numbers |
| sign | whether a neuron's activation is positive or negative; the neuron map lists contexts for each sign | + or − |
| Δ | the weight difference F − S, per tensor | F32 values |
| Δ(n), ‖Δ(n)‖ | Δ restricted to neuron n, and its Frobenius norm | ‖Δ(n)‖ ≥ 0 |
| F′, Δ′ | the dense fit: S trained on the CUTE share of the training text alone, used as a second donor; Δ′ = F′ − S | one model state |
| D_c | the training shard of CUTE-style character text, `data/cute_style_character/shard_00000000.jsonl.zst` of `bolmo_mix` | 56.8 MB |
| D_o | one shard of ordinary training text from `bolmo_mix`, named at pre-registration 1 | one file |
| circuit | the field's term: a set of existing neurons, and the weights between them, that together compute a skill | neurons |
| deciding position | for one item, the body position whose output predicts gold byte j*, S's first wrong answer byte under `decode`, the field's first divergence (Zhou 2605.07284; the first divergent token, Deiseroth et al. 2311.01544) (the first gold byte that is not a space when S gets the item right), read on the prompt plus gold[:j*], teacher-forced, on the parse `generate` builds (§3.8, C51); the same j* for every model and state read on the item; `acts` returns its index as `decides`, and every per-item instrument also reads another answer row with `offset=` | one position per item |
| realized change | the mean norm of the change in the residual stream at the deciding positions of a fixed item set, θ against S, written per entry by `realized_change` (§3.8). The mean runs over the items whose deciding parse θ keeps; `parse_differs` counts the others (v2.7) | F32 norm |
| attribution | the field's term (attribution patching, Syed et al. 2023, arXiv 2310.10348): one neuron's activation times the gradient of the folded gold logit with respect to that activation, through all later layers, from one backward pass; the first-order estimate of the logit's drop when the neuron is zeroed. `attribution` in the helper library (§2.0, §3.8) | logit units, per neuron |
| copy effect | for one neuron or a set: the items whose `decode` result changes when F's gate-projection row, up-projection row and down-projection column are copied into S (`copy_effect`, §2.0) | items gained and lost |
| ulp | unit in the last place: the gap between a float32 number and the next one up | one step of float32 |
| keystone neurons | the field's term (Ji et al. 2605.24846): neurons whose zeroing collapses the model; here, the neurons of top mean \|activation\| on one prompt per task family, intersected (stage A) | neurons |
| DARE sample | the field's term (DARE 2311.03099): a uniformly random fraction q of Δ's entries, each scaled by 1/q, added to S (adoption A17) | q = 0.001 or 0.01 |

**Tasks and scores**

| label | what it is | unit or range |
|---|---|---|
| CUTE | the published benchmark of character and word editing that the tasks come from; we use 12 of its 14 tasks and drop `orth` and `sem` | 14,000 published items |
| `spell` | write the word's letters separated by spaces | percent correct, 0 to 100 |
| `spell_inverse` | write the word whose letters are given separated by spaces | percent correct |
| `contains_char` | answer Yes or No: is the letter in the word | percent correct; chance 50 |
| `ins_char` | add a letter after every instance of a second letter in a word | percent correct |
| `del_char` | delete every instance of a letter in a word | percent correct |
| `sub_char` | substitute one letter in a word with a second letter | percent correct |
| `swap_char` | swap the positions of two letters in a word | percent correct |
| `contains_word` | answer Yes or No: is the word in the sentence, ignoring case | percent correct; chance 50 |
| `ins_word` | add a word after every instance of a second word in a sentence | percent correct |
| `del_word` | delete every instance of a word in a sentence | percent correct |
| `sub_word` | substitute one word in a sentence with a second word | percent correct |
| `swap_word` | swap the positions of two words in a sentence | percent correct |
| character tasks, word tasks | the first seven tasks above, and the last five | 7 and 5 tasks |
| `decode` | the scorer: greedy generation, correct when the first L generated bytes equal the gold answer (§3.3) | correct or not, per item |
| `decode_tf` | the teacher-forced scorer: one forward pass on the context plus the gold answer (§3.3). Cancelled on 2026-11-07 (§7); the cause of its zero was found and fixed on 2026-11-08, and the fixed scorer has not been rerun | correct or not, per item |
| `decode_strict`, `token_decode`, `fold`, `ffold`, `joint` | the other scorers of §3.3 | per item |
| L | the gold answer's length | bytes |
| p, P | a patch (§3.2) | one patch |
| C(p) | the score of S with patch p applied: the mean over the 12 tasks of percent correct by `decode` | points, 0 to 100 |
| gap | C(F) − C(S) | points |
| gap_p, gap_f | the gap on published words, and on fresh words | points |
| G(p) | the gain of patch p: C(p) − C(S) | points, −100 to 100 |
| G per task | C(p) − C(S) on one task; printed beside every mean (opening O4) | points |
| break rate | the share of `check` items correct under S and wrong under θ (adoption A8). Its floor is the `break_dev` of the empty patch `R1.empty`, S read a second time (stage A, review U6): a break rate at or below the floor is not a change | 0 to 1 |
| SE, paired SE | standard error; the paired SE is the SE of a difference read on the same items | points |
| η, `eta` | the smallest lead shown to editors as a change: 2 × SE of the current best against the top challenger (§5.4) | points |
| α | the dose: θ(α) = S + α(apply(S, p) − S) | 0 to 1 |
| T | the tasks where F's lower bound on gain over S exceeds 5 points on `check`, fixed at pre-registration 2 | 0 to 12 tasks |
| D | W1's contrast: G(`L` pick) − G(`N` pick) on the held-out set (§10) | points |
| `carry` | the results-table field cos²(P, Δ restricted to P's support); it reads "carries" above 0.5 and above the shuffled comparison, else "adds" | 0 to 1 |

**Patches and sizes**

| label | what it is | unit or range |
|---|---|---|
| N | the size of a patch: F32 stored numbers, summed over its ops (§3.2). Class `N` is always written in backticks | integer ≥ 0 |
| patch size | one point on the list N ∈ {1, 3.16} × 10^k, from 10³ to 10⁸ (§3.7) | stored numbers |
| cap | the largest N a patch may have at a given step | stored numbers |
| S50 | the smallest patch size at which the best class `N` entry reaches G ≥ 0.5·gap on `check` | stored numbers |
| ratio | G/gap at S50 | 0 to 1 |
| P0 | the start patch for editors: the class `N` entry at S50 with the largest G on `check`, then the smallest N, then the entry id. After round 2, each cap has its own P0 | one patch |
| k | an integer defined where it is used: the exponent in 10^k, the number of entries a `sparse` op sets, the number of last body layers in H2, the round number in `rounds/Rk/`, or the number of a set of rounds | integer |

**Item sets and folders**

| label | what it is | unit or range |
|---|---|---|
| `dev` | the development set, visible to editors: 100 words and 100 sentences per task | 1,200 items, drawn once per set of rounds |
| `check` | the selection set: 200 per task, drawn fresh every round. Editors see rounded totals only, 3 calls per run. A plain "check" with no backticks is a test that must pass | 2,400 items |
| `sealed` | the held-out set: 500 per task, in a separate bucket, scored once at the close of round 5 | 6,000 items |
| `sealed_w0` | the interim held-out set: 250 per task, scored once after round 3, for W0 only | 3,000 items |
| `probe` | 6 items per task plus 24 ordinary passages, fixed, for activation reads | 96 items |
| copy-effect set | 50 `dev` items of the ten generation tasks (never `contains_char` or `contains_word`, C50) that `decode` scores right on F and wrong on S, drawn once with a fixed seed, spread over the tasks that have such items; the items of the copy-effect map and of the check on `attribution` (stage A) | 50 items |
| the 1,200 published items | the 100 published CUTE items per task of the smoke item-set folder that the preliminary measurements scored; S's and F's `decode` outputs on them are saved in `twin_S_decode.parquet` and `twin_F_decode.parquet` | 1,200 items |
| published | CUTE's published test items | 14,000 items |
| `guard_proxy` | the 100 items per retained task that follow the 2,000 of the held-out read; editors see these | 100 per task |
| `train_words`, `train_rand_words` | word lists editors may build items from; the builder asserts they do not meet the pool | word lists |
| fresh words | words drawn from the pool for `dev`, `check` and the held-out sets; none is a published CUTE word | |
| item-set folder | `results/bytegraft/bank/season_<k>/`: the item sets, D_c, D_o and the word lists of one set of rounds, hashed in `bank/manifest.json` | one S3 folder |
| the editor's data folder | the read-only folder of saved results that editors and reader runs see (§9.2), at `/work/bank` on an instance | one folder |
| saved | written to S3 by a job, so a later read needs no rerun | |

**Rounds, runs and jobs**

| label | what it is | unit or range |
|---|---|---|
| round | one cycle of Plan, Run, Read, Diagnose and Next (§5.1) | |
| set of rounds | rounds 0 to 5, which share one `dev` and one held-out set. Round 0 builds the instruments; rounds 1 to 5 share the held-out set. Paths and flags call it `season` (`season_1/`, `--season 1`) | numbered 1, 2, … |
| round 0 | the instrument checks of §7 | |
| L1 to L8 | the preliminary measurements, taken before pre-registration 1 on published and training-list words only (§8) | 8 reads |
| stage A, stage B | the two halves of round 1: A holds reads and the two 300-number fits of adoption A4; B holds the other fits | |
| research pass | the literature pass of `MISSION.md` item 9, the first row of every round; it writes `research_pass_<date>.md` and adds rows to `LIT_surgery.md` | one per round |
| rounds 1 to 5 | 1 measure and map; 2 coherence head-to-head; 3 first editors; 4 combine and shrink; 5 long shots and the held-out read (§8) | |
| pre-registration 1, 2 | the git tags `bytegraft-freeze-1` (formulas, before any candidate reads `check`) and `bytegraft-freeze-2` (after round 1, filled mechanically) | |
| `bytegraft-nonllm-<k>` | the git tag that fixes the non-LLM recipes of set k of rounds before its first editor turn | |
| R1 | the known-answer run: the editor gets F with a planted defect and must restore it (§8) | one editor run |
| R-A, R-B, R-3, R-4 | the reader runs: one Opus run through the API, text in and text out, with no GPU, that reads saved results and writes `DIAGNOSIS.md`, after round 1 stage A, after stage B, after round 3 and after round 4; its dollars are recorded per run | four runs, plus two control runs beside R-A (adoption A12) |
| angle | the suggested first line of attack written into one editor run's goal text through the template key `{angle}`, recorded in the run's config as `angle`; the editor may drop it after its first read (§9.7) | one of six, or `none` |
| J0a, J0b, J0c | the three round-0 jobs: `ids` (body identity), `env` (environment and rates) and `sandbox` | three jobs |
| J5a | the job that accepted the `repeat` op | one job |
| G-BODY, G-IDENT, G-CUTE, G-DECODE, G-GRAD, G-APPLY, G-TWIN, G-SEAL, G-DRY | the names of the checks in §7's table, as job metrics write them (`G_BODY`, …). Each must pass before the instrument it tests counts. G-TWIN is the agreement check between `decode_tf` and `decode` | pass or fail |
| `rates` | the round 1 stage A job that remeasures the rates of §16 | one job |
| `hnetroom` | the side job that tests whether H-Net holds bits our byte models lack (§11.3) | one job |
| swap map | C of S with one part replaced by F's part, and with every part but one replaced; v2.6 adds F's body and F's decoder together (opening O1) | 11 states |
| layer map | C of S with F's body layers put in, one layer at a time and as the last k layers; v2.6 adds layers {0, 15}, layers {0, 15} with F's decoder, and layers 0 to 3 (opening O2) | 35 states |
| neuron map | for chosen neurons, the 20 contexts of strongest activation per sign, on S and on F (§8, stage A item 12) | per neuron |
| loop, kernel, scorer | the three processes of an editor run: the API caller; the sandboxed Python process the editor runs code in; and the process that holds `check` and writes commits (§9.1) | |
| f | the factor that scales the planned H100 clocks to the L40S; 1.5 for every clock in this file | ratio |
| `t_dev`, `t_fit` | the seconds one `dev` scoring and one 5M-token fit take, given to the editor | seconds |
| GPU-h, instance-h | hours of one GPU; hours of one billed instance | hours |

**Entries and the results table**

| label | what it is | unit or range |
|---|---|---|
| entry | one patch with its record: chain, parents, class and scores | |
| chain | a list of method steps, each fed the previous step's output | steps |
| family | the set of tool classes in a chain plus its support selector | |
| class `N`, `L`, `R` | entries with no LLM step and a recipe fixed at `bytegraft-nonllm-<k>`; entries with any LLM step or LLM ancestor; scripts with no LLM ancestor written after reading an LLM record (§4.2) | |
| the results table | `board.jsonl`, one row per entry, and `BOARD.md` generated from it (§4.3) | |
| archive, frontier | every saved patch; and the best G at each size, one slot per family (§4.4) | |
| current best, challenger | the entry the results table ranks first; each of the next three, rescored on every new `check` | |
| pick, shortlist | the entry chosen for the held-out read at a cap; the list of picks (§5.5) | |
| allotment | the kernel seconds, turns, dollars and 3 `check` calls that every editor run gets in equal amount (§9.3) | |
| arm | one method in a comparison | |
| stamp | a label printed beside a result: `SKILL`, `METHOD`, `TOOLS`, `R-BAR`, `HINTED`, `RECALLED` (§10), `FLOAT-DRIFT` (G-IDENT), `BODY=O` and `BODY=NEAR` (G-BODY), and `CANCELLED` (does not count) | |
| W1 conditions | beats search, broad, specific, retained, generation, LLM adds, replays and size (§10) | pass or fail each |
| `default_replay` | the class `N` recipe that replaces every LLM step of a pick with `fit`, `prune` and `gains` (§10) | |

**Wins, hypotheses and predictions**

| label | what it is | unit or range |
|---|---|---|
| W0 to W4 | the five wins of §2.1, in order | |
| R-SMALL, R-LLM, R-COHERE, R-DONOR, R-BODY, R-RATE, R-PROCEDURE, R-ARTIFACT, R-CIRCUIT | the working directions of §2.3, each with what it predicts and the read that moves us to another direction | |
| H1 to H4 | the four predictions of the circuit hypothesis (§2.4) | |
| Y1 to Y37 | the predictions of §15; Y1 to Y25 carry a chance, Y26 to Y37 carry the observation that refutes each | probability, 0 to 1 |

**IDs from other files**

| label | what it is |
|---|---|
| C1 to C50 | the changes since v1.0 (§1.1) |
| review W1, review C1 to C8, review U1 to U6 | findings of `review_2026-11-08_instruments.md`, the adversarial review of the per-item instruments at commit `f40a466e5`. Always written with the word "review", since C1 to C50 in this file are the changes since v1.0; status of each in `instruments_2026-11-08.md` §9.1 |
| stage A review W1, C1 to C7, U1 to U5, N1 to N5 | findings of `review_2026-11-08_stage_a.md`, the adversarial review of stage A's reads at commits `b217c9cd3` and `2c9db5965`. Always written with the words "stage A review"; status of each in `instruments_2026-11-08.md` §10 |
| adoption A1 to A19, adoption L1 to L7 | rows of `adoptions_2026-11-08.md`: adopt now, and round 3 and later. Always written with the word "adoption", since L1 to L8 in this file are the preliminary measurements and "stage A" is a half of round 1 |
| opening O1 to O8, opening P1 to P4 | sections of `openings_2026-11-08.md`. Always written with the word "opening", since O is the token-level model and P a patch |
| decision D1, D2 | the two decisions for the user in `adoptions_2026-11-08.md`. Always written with the word "decision", since D is W1's contrast |
| research pass 1 | `research_pass_2026-11-08.md`: 58 searches, 33 papers and repositories read in full, merged into `LIT_surgery.md` §9 |
| `studies/next/20_ABSTRACT.md` | the user's own most recent study, in the main repository (branch `clean-neurons`, commit `dd0556111`), the source of adoptions A17 to A19 |
| T1 to T19 | the threats (§12) |
| critic C, T, B and P numbers | findings in `review_2026-11-05_critic_v1.md` (C, T) and `review_2026-11-05_critic_v2.md` (B, P) |
| F1 to F11 | findings in `review_2026-11-07_lenses.md` |
| K12, K17 | ideas K1 to K17 of `RESEARCH_methods.md` |
| I1, I9, I10, D6, D7 | ideas in `IDEAS.md` |
| Q3, Q4, Q5 | questions in `RESEARCH_bolmo.md` |
| A4, C9 of `RESEARCH_harness.md` | sections of `RESEARCH_harness.md`, always named with the file |
| E2 | the instruments study's experiment on the weight-space-programming edit (`studies/instruments/results/RESULTS.md`, Results 22 to 27) |
| Exp 8, Exp 9 | experiments of the Weight-Space Programming post and of HomoHabilis (`LIT_surgery.md` §8) |
| Theory A | the first theory of `studies/already-clean/THEORIES.md` |
| J | v1.0's two-skill objective (math and CUTE), dropped in v2 (C11); its formula is in v1.0, which these documents do not restate |

**Other labels**

| label | what it is | unit or range |
|---|---|---|
| OPEN, HIDDEN | editor arms with the weights readable, and with the weights hidden (§11.4) | |
| DISCOVERY, CONFIRMATORY | the tag in `REGISTRY.md` for a number found while exploring, and for one from the pre-registered held-out test | |
| U | the Mann-Whitney U statistic of the rank test in `METHOD` | count |
| E[max] | the expected maximum of N draws of noise, printed beside each new best (§5.4) | in SE |
| B, H in §11.3 | the Bolmo model and the H-Net model in the mix formula; w is the mix weight | w from 0 to 1 |

Numbers that were assumed rather than measured have a mark in place: "(measured: <file>, <key>)" once a job has measured them, or "(assumed; measured by <job>)". The file of the preliminary-measurement job `look2` is `s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/metrics.json`, written "`look2` metrics" below; its keys sit under `steps`.

---

**The goal.** Find the smallest weight patch that gives a language model a skill it lacks, written by an LLM editor working with every tool we have. First
skill: Bolmo's character understanding, CUTE, a published gap of 31 points between S and F. Then transfer that patch into a token-level model,
repeat on a second skill, and bring in H-Net's dynamic boundaries.

**How we get there.** A fixed scoreboard, open methods, and rounds. Any method may enter and any two may chain. Weight-space programming will most likely fall short
at first, and that is the plan: every round teaches us why, and the next round tests that answer. We try until it works.

No round has run. The first set of rounds is rounds 0 to 5: about 159 L40S GPU-h (assumed; §16 shows the arithmetic, measured by the round jobs), plus 22 to 35 hours of LLM thinking time on billed instances (assumed; measured by the editor runs), 11 editor runs, 4 reader runs and 2 reader control runs through the API, and the known-answer run R1 (§16). Round 1 has no editor; its reader runs read saved data only.

v2.5, 2026-11-07, applies `review_2026-11-07_lenses.md`: the agent enters at the first number; every `dev` read was to go through the teacher-forced scorer once the agreement check passed (it failed, and `decode` scores everything, §7); and the clean-neuron circuit hypothesis is written down with the reads that can refute it (§2.4).

v2.6, 2026-11-08, applies `MISSION.md` items 5, 7, 8 and 9 and the decisions of `adoptions_2026-11-08.md`: the method is the editor reasoning item by item and neuron by neuron, with per-item instruments (§2.0); stage A opens with the one-ulp read, the DARE sample and the copy-effect map; stage B's comparison set is the field's learned mask; gradient attributions run in fp32 and random comparisons are matched on realized change (§3.8); every round starts with a research pass; no instrument's numbers enter a table before its known-answer check exists.

v2.7, 2026-11-08, applies `review_2026-11-08_instruments.md` and makes the text say what the stage A code at commit `b217c9cd3` does (the addendum C47 to C50, the same day, records the code at `b8926b9b8` and the coordinator's two rule changes after `review_2026-11-08_stage_a.md`: the deciding row and the check on `attribution`): `direct_effect` is renamed `attribution`, since it is attribution patching, not the field's direct effect (§2.0); its check against exact ablation is defined to the sign, the unit and the neurons (§3.8, Y34); stage A opens with the empty patch, the deciding-row check and S and F read again on the 1,200 published items, before A1 (§8); entries record the support neurons without a reason and the tensors changed outside the body MLPs (§4.3); every realized-change comparison runs over the items whose parse θ keeps (§3.8); where the code still differs from the text, §8 lists the difference as a deviation to resolve; §16 costs the reads as the code makes them.

---

## 0. Mindset

This section governs every other one, and every editor prompt, note and report.

**The user's words, 2026-11-05.** "Learn from everything. Everything is a lesson!" "If it didn't work we figure out why and try until it works!" "do not just set up
yourself for not to lose, but play to actually win." "NEVER introduce 'not possible' attitude." "We just want high leverage and what will truly work the best."

| rule | what it means in practice |
|---|---|
| Everything is a lesson | Every entry ends with four lines: what we tried, what happened, what it taught us, what we try next |
| Figure out why | A shortfall gets a written diagnosis with evidence. The next round holds a run aimed at that diagnosis |
| Try until it works | No result ends the program. Spending pauses stop it for the user's decision, with the lessons and the next plan in hand |
| Results are scoped | Write "not yet, at this size and budget, with these methods". Never "not possible" |
| Play to win | Each round spends real budget on the best idea and on long shots. Every tool is open |
| Open-minded | Any method may enter. A family with no entry yet gets a turn. New ideas go on top of `IDEAS.md` |
| Curious about failure | A clear failure with a reason is worth more than an unexplained success. We enjoy finding out why |
| Exact numbers | Optimism lives in what we try next. Numbers stay exact, with intervals and with the comparisons named (random neurons of the same count, the seed-to-seed spread, chance), because a lesson from a shaded number points the wrong way |
| Clean neurons | The working hypothesis is the essay's (Cammarata, "Neural Networks Are Already Clean", Goodfire, Oct 2026): a new skill is a circuit through existing neurons, built late, by retuning their input rows and output columns. "A new computation doesn't necessarily need its own neuron." Patches are counted and chosen in neurons, and §2.4 states the predictions with their refuters |
| Bitter lesson | The essay's own line: "scaling ordinary investigation beats engineering a clever new decomposition." The user, 2026-11-07: "using LLM agents and engineering rather than math to gain practical advantage." So the agent reads the diff, proposes, edits and measures from the first number, and the harness, tools and data capture are the leverage. Decompositions stay on the list as tools it may call; none leads |

Instruments stay strict for the same reason. A broken scorer would teach us something false.

---

## 1. Status and provenance

The plan of record from 2026-11-10 is `GRAFT.md`; this file stays for phase 1's scoring rules and instruments.

| item | value |
|---|---|
| status | DRAFT v2.7. Benchmark and confirmation rules are pre-registered once fixed. Rounds are exploration, labelled so |
| pre-registrations, none made | Pre-registration 1, tag `bytegraft-freeze-1`: formulas, before any candidate reads `check`, with the sha256 of `RESEARCH_methods.md`. Pre-registration 2, tag `bytegraft-freeze-2`, after round 1, filled mechanically: S50, T, the clustered-to-plain SE ratio, `check` size, η's first value and the KL line. KL line: the smallest KL(S ‖ θ) on D_o among round 1 entries whose mean retained score falls more than 3 points below S. If none does, KL(S ‖ F) on D_o. `bytegraft-nonllm-<k>`: non-LLM recipes, before the first editor turn of set k of rounds |
| worktree | `/Users/abaybektursun/projects/interp_research-bytegraft`, branch `research/bytegraft`, from `cd031af32` |
| parents | `FRAME.md`, `IDEAS.md`, `LIT_bytes.md`, `LIT_surgery.md`, `BRAINSTORM_design.md`, `BRAINSTORM_attack.md`, `RESEARCH_bolmo.md`, `RESEARCH_harness.md`, `RESEARCH_repair.md`, `RESEARCH_methods.md`, `review_2026-11-05_critic_v1.md`, `review_2026-11-05_verify_v1.md`, `review_2026-11-05_critic_v2.md`, `review_2026-11-05_verify_v2.md`, `review_2026-11-05_closure_v2_1.md`, `review_2026-11-05_common_sense.md`, `NOTES_core.md`, `NOTES_harness.md`, `ENGINEERING.md`, `review_2026-11-07_lenses.md`; v2.6: `MISSION.md`, `openings_2026-11-08.md`, `adoptions_2026-11-08.md`, `instruments_2026-11-08.md`, `research_pass_2026-11-08.md`; v2.7: `review_2026-11-08_instruments.md` |
| adopted by reference | `RESEARCH_methods.md` sections "Default coherence step", C, D, E and "First five rounds". Its outcome tables are this spec's decision rules. Where the two differ, this file wins, and §8 lists the differences |
| idea implemented | I9 and I10 at the top of `IDEAS.md` |

### 1.1 What changed from v1.0

v1.0 asked one question and stopped at its first negative. The user re-pointed it the same day.

| # | change | why |
|---|---|---|
| C1 | Target is the smallest patch that installs a skill, on CUTE at 1B | 31-point room against about 6.4, far cheaper reads, and it tests the open problem of adding an ability |
| C2 | The study is a program: fixed scoreboard, open methods, rounds, sets of rounds | The user's direction. First attempts are expected to fall short |
| C3 | Stop labels are gone. Every outcome leads to a next move | Critic C9, and the user |
| C4 | Patch size has one unit, and a patch applies to the recipient alone | Critic T1 |
| C5 | The cap comes from the non-LLM curve, at S50 | Critic T2: every method has room both ways |
| C6 | `decode` is the scorer on `dev`, `check` and `sealed`. `fold` is for reproduction only | Critic C5 |
| C7 | `check` is drawn fresh each round. One held-out set per set of rounds | K12, 2610.09239 |
| C8 | The first editor has full power, with GPU code and autograd. Access ablations come after something works | Play to win. It also makes the harness far simpler. OPEN against HIDDEN moves to §11 |
| C9 | Masked fit and other coherence steps join the results table, and a chain is an entry | I10 |
| C10 | IFEval moves to its own addendum after the first skill, CUTE at 1B | Critic T7 |
| C11 | Math, J and the 7B decode budget leave the primary | They were v1.0's target |
| C12 | Data contract, §6 | The user: "must capture all the experiment data so we can analyze deep" |
| C13 | v2.1: non-LLM recipes are fixed before each set of rounds' editors; classes `N`, `L`, `R` come from lineage | LLM ideas must not feed the other side (critic B3) |
| C14 | v2.1: lessons are tested predictions, in `lessons.jsonl` | A lesson that is never scored does not compound (critic B13) |
| C15 | v2.1: 6 editors run in sequence on a read-only data folder and archive, after 4 parallel runs | The saved data helps the side that can read and reason. Toy model only, 5.68 against 3.35 points at 5 runs; the assumption that gain does not depend on start point is unverified |
| C17 | v2.3: measure first. L1 to L6 and an LLM test run come before pre-registration 1. No new rule enters until the first number is in hand, and after that each new rule names the observation that required it | After 5 reviews, one hour of coding found 20 more spec problems. Contact finds what reading does not |
| C18 | v2.3: W0 added below W1. Scores split by token count | 882 of 888 published test words are one token, against 104 of about 26,000 fresh words |
| C16 | v2.1: forced per-byte parse and a CUTE-only donor F′ join round 1 | The cheapest open reads in the program (critic P1, P2) |
| C19 | v2.5: reader runs after stage A, stage B, round 3 and round 4; editors start from the first P0, in parallel with round 2 | The bitter lesson: the agent does the investigation from the first number (`review_2026-11-07_lenses.md` F1) |
| C20 | v2.5: `decode_tf`, the teacher-forced scorer, scores `dev` once the agreement check passes; `check` and `sealed` stay on `decode`. The check failed on 2026-11-07, so `decode_tf` is cancelled (§7) | `decode` at 0.23 s per item made every editor read 4 times slower than planned (F2) |
| C21 | v2.5: §2.4 circuit hypothesis; layer map, accuracy with one slice kept, and F's body into O join stage A | The clean-neuron lens, with reads that can refute it (F3, F4, F5, F9) |
| C22 | v2.5: neuron map in the editor's data folder, `top_contexts` helper, goal text v2 | The editor can read what a neuron does (F6, F11) |
| C23 | v2.5: the known-answer run R1, a planted defect | An instrument shows what it outputs when the answer is known (F7) |
| C24 | v2.5: interim W0 read on `sealed_w0` at the close of round 3 | The first confirmed number lands two rounds earlier (F8) |
| C25 | v2.5: the renewal replaces every fixed limit; allotments stay | The user's rule of 2026-11-06, HANDOFF step 1, with the network correction (F10) |
| C26 | v2.6: §2.0 states the method as `MISSION.md` item 7 does and names the editor's per-item instruments: `acts`, `patch`, `ablate_effect`, `attribution`, `step`, `copy_effect`, `write_neuron` | The user, 2026-11-08: "LLMs should be low-level engineers that figure out much smaller-scale mechanistical interactions" |
| C27 | v2.6: candidate neurons come from the copy effect on the copy-effect set and from per-item tracing; the norm-ranked list stays in the editor's data folder as a labelled comparison | Adoption A2, from Sun et al. 2604.13694: weight-ranked and activation-ranked top-20 overlapped 0.34 to 0.37 |
| C28 | v2.6: stage A opens with, by adoption number: the one-ulp read (adoption A1), the DARE sample (A17), the check of `attribution` (A18), the copy-effect map (A2), the position-dependent graft (A3), the per-neuron scaling fit (A4), the direction read (A5), the gate-row ablation (A6), the keystone count (A13), the layer-correlation line (A16); and by opening number: the swap-map and layer-map entries (openings O1, O2), the `contains_char` item read (O5) and G per task beside every mean (O4) | Adoptions; openings O1 to O5 |
| C29 | v2.6: stage B's comparison set is adoption A7's (dense fit, learned mask over Δ, top-\|Δ\| entries, whole neurons by ‖Δ(n)‖, the DARE sample); v2.5's fits on four selectors and with no Δ at two sizes are dropped | The learned mask is the field's best non-LLM method for this task (Panigrahi 2302.06600, He et al. 2408.13656) |
| C30 | v2.6: every gradient attribution runs in fp32; `attribution` reaches the editor only after its Spearman against exact ablation is recorded (§3.8) | Adoption A18: the same instrument read 0.960 in fp32 and 0.100 in bf16 (`studies/next/20_ABSTRACT.md`) |
| C31 | v2.6: random comparison patches are matched on realized change, not on count or weight norm, and scaled to match before their score counts (§3.8) | Adoption A19: a weight-norm-matched random write moved the residual stream 1.3 to 2.5 times more (`studies/next/20_ABSTRACT.md`) |
| C32 | v2.6: every round starts with a research pass (§5.1, §8) | `MISSION.md` item 9 |
| C33 | v2.6: round 3 holds two editor runs with identical goal text, P0 and allotment; adoptions L1 to L7 are placed in rounds 3 to 5; round 5's three runs become adoption L3's pair and adoption L1 | Adoptions A9 and L1 to L7 |
| C34 | v2.6: reader runs and neuron job lines run through the API with their dollars recorded per run; two reader control runs (shuffled identities, mixed contexts) beside R-A | `MISSION.md` item 8; adoption A12 |
| C35 | v2.6: an instrument's numbers enter no table until its known-answer check exists | `MISSION.md` item 5; `instruments_2026-11-08.md` §6 lists the instruments without one |
| C36 | v2.6: every entry records break rate, KL(S ‖ θ) at `dev` prompt positions, realized change, the tool-use record, wall-clock seconds and dollars, and the count of S's 100 largest-magnitude entries in its support; R1 scores the editor's reasons against the planted set | Adoptions A8, A10, A11, A14, A15, A19 |
| C37 | v2.6: each editor run gets a suggested first angle; tools an editor writes are harvested into the next round's toolkit (§9.7) | Opening P1 |
| C38 | v2.6: predictions Y26 to Y35 (§15) | Adoptions A1 to A6, A17 to A19; opening O1 |
| C39 | v2.6: §16 recomputed: about 157 GPU-h with `decode` scoring everything, four scorer processes, the new reads and fits; the rounds hold 11 editor runs, where v2.5 wrote 12 | The teacher-forced scorer is cancelled (§7); adoptions; §8's round table counts 5, 3 and 3 editor runs |
| C40 | v2.7: `direct_effect` is renamed `attribution` everywhere in this file; §2.0 says it is attribution patching (Syed et al. 2023), activation × gradient through all later layers, not the field's direct effect | Review, "change no number" item 4; `MISSION.md` item 6 |
| C41 | v2.7: the check on `attribution` (§3.8, adoption A18, Y34) is Spearman(`attribution`, −`logit_change`) in float64 over 50 neurons (the top 25 by \|attribution\| and 25 drawn uniformly) on F, at the last body layer, on the first copy-effect item; the count of the 50 at or below the two-forward spread is recorded; the read runs with the default environment and with `TRITON_F32_DEFAULT=ieee`, both recorded; `attribution` reaches an editor only when its run config names a recorded check ≥ 0.7. Its 50 neurons are replaced by C50 | Review W1 (opposite sign and unit of the old pair), U2 (TF32 in the mLSTM kernels), U3 (which 50, ties at zero), C2 (offered with no record) |
| C42 | v2.7: stage A runs in the code's order; before A1 come the empty patch `R1.empty`, whose `break_dev` is the floor for every break rate, the deciding-row check on the 1,200 published items against the stored `decode` rows (tolerance 1e-4; a mismatch stops the job), and S and F read again on the 1,200 in the same job (§8) | Review U6, U1; code at `b217c9cd3` |
| C43 | v2.7: entry fields `unexplained` (support neurons with no reason row) and `changed_outside_neurons` (tensors changed outside the body MLPs); `read_share` over the naming tools only, `acts` counted apart; R1's precision and recall on the standing commit's support, the whole-file score beside it (§4.3, §8) | Review C1, C4, C6 |
| C44 | v2.7: `realized_change` and `step` carry `parse_differs`; the residual means, and adoption A19's dose match, run over the items whose parse θ keeps; `patch` and `step` run the donor under the host's mask; `ablate_effect` also returns `logit_change` and `logprob_change` in float64 (§2.0, §3.8) | Review C7, C3, W1; code at `b217c9cd3` |
| C45 | v2.7: §8 "Stage A as the code runs it": each place where the code at `b217c9cd3` differed from the text, now written as the code does it or marked a deviation to resolve with its reason | `MISSION.md` item 5: no wrong assumption reaches a claim |
| C46 | v2.7: §16 costs the reads as the code makes them: the copy-effect map at 15,050 `decode` items with S's rows cached, the three reads before A1, and each random comparison read unscaled and dosed; about 158.6 GPU-h | Code at `b217c9cd3`; review, "change no number" item 3 |
| C47 | v2.7 addendum, code `b8926b9b8`: the builder of the editor's data folder drops each neuron-map context that holds a drawn `check` word from the folder's `neurons_topk/S.json` and `F.json`, turns each such word in a prose file into `[word]`, records the counts in the folder's `mount.json`, then runs the unchanged scan, where a hit in any other record raises (§9.2) | Stage A review U5: the scan would refuse the folder once it held the neuron map's contexts of ordinary text |
| C48 | v2.7 addendum, code `b8926b9b8`: round 1's worker count is chosen at the start of each stage's reads from the free GPU and host memory with S, F and the working model loaded, min(3, ⌊(free GPU GB − 4) / 6.5⌋, ⌊(free host GB − 8) / 6.5⌋), at least 1, recorded under `readers`; O leaves memory after the O reads (§16) | Stage A review U3: three parked workers and the job's models on a 64 GiB host Amended 2026-11-09 after GPU smoke test 1 (a worker died at `model.to` with 56 MiB free): the boot count is the most workers started; before every multi-process read the job returns its allocator's free blocks to the driver and takes min(started, ⌊(free GPU − 4 GB) / 6.5 GB⌋) workers, 0 meaning it reads alone, recorded per read with the free memory. A dead worker fails the read with its exit code and stderr, and its pool is not read again Each worker reports its peak allocated GPU memory per read, kept in the record (review U3) |
| C49 | v2.7 addendum: the deciding row is the body row that predicts the first gold byte that is not a space; a gold with a leading space is read on the prompt plus that space, teacher-forced by one byte, on `generate`'s parse; every per-item instrument uses that row and its records carry `deciding_offset` and `deciding_gold_byte`; the deciding-row check compares at the matching stored position (§3.8, §8) | Stage A review W1; the coordinator's decision of 2026-11-08, before any round-1 data. 1,000 of the 1,200 published golds begin with a space, 100 in each task but `contains_char` and `contains_word`, and look2's F wrote that space first on all 1,000 (`twin_F_decode.parquet`, read offline 2026-11-08) |
| C51 | v2.7 addendum (2026-11-09): the deciding row moves to the row that predicts S's first wrong answer byte under `decode`, the first divergence of Zhou 2605.07284 and the first divergent token of Deiseroth et al. 2311.01544 (j*, the item's `first_error` on S), fixed by S and the same for every state read on the item; when S gets the item right, C49's byte. The input is the prompt plus gold[:j*], teacher-forced, on the parse `generate` builds (C49's construction, carried to every answer byte); every per-item instrument reads this row by default and any answer row with `offset=`; records carry `deciding_rule` beside `deciding_offset` and `deciding_gold_byte`; the deciding-row check compares at j* (§3.8, §8) | The coordinator's decision of 2026-11-09, before any round-1 data, on a measurement of the stored rows (`results/bytegraft/look2/1/twin/out/twin_S_decode.parquet` and `twin_F_decode.parquet`, recomputed by the code agent the same day, `JOURNAL.md` 2026-11-09): of the 350 published items in the ten generation tasks that F gets right and S wrong, S's first error is at C49's byte on 127 (36.3%); on 222 of the other 223, S ranks C49's byte first, and on 1 S errs before it. Stage A review W1 had named S's `first_error` |
| C53 | v2.7 addendum (2026-11-09): the deciding-row check and A3's row-position check stop the job only when `_decide` and `generate` differ beyond float rounding. Per compared item: |Δ log p| of the gold byte at j*, the top-two logit margin at j*, each compared boundary bit with its two-class margin, and the forwards `_decide` took. "Equal": every item within 1e-4 in probability and every byte and bit equal. "Equal within float rounding": the median |Δ log p| at most 0.005 and the 99th percentile at most 0.05, the picked byte equal on every item whose top-two margin is above 0.1 logit, and every bit equal where its two-class margin is above 0.1. Anything else stops the job with the ids. The check compares with this job's own `bases` rows (look2's stored rows a recorded comparison that never stops the job), and adds the invariant that on items read by S's first wrong byte S's pick at j* is not the gold byte (a violation above the margin line stops the job). A diagnostic decides nothing: the same comparison on the first 50 items in a child under `TRITON_F32_DEFAULT=ieee`, and one fp32 `tl.dot` against float64 in each environment. It replaces "tolerance 1e-4, a mismatch stops the job" (§8) | The review of b0051894d (`review_2026-11-09_c51.md`, C1 and U1) and the coordinator's decision of 2026-11-09, before any data. The row compared is contested by construction (S's gold probability at j*: median 0.164, 90th percentile 0.357 on the 350): at p = 0.164, p(1 − p) = 0.137, so a logit difference of 7.3e-4 between the cached step kernel and the chunkwise kernel fails 1e-4 with the convention right. A wrong row or a wrong parse moves log p by tenths on most items and moves bytes at large margins, so the lines have room to fail |
| C52 | v2.7 addendum (2026-11-09), from research pass 2's adoptions (`adoptions_2026-11-09.md`): (B4) every per-item instrument's record carries the margin at the deciding row, the larger of the gold byte's two class logits minus the larger of the two class logits of the byte S wrote at j*, whose sign is the outcome under `generate`'s argmax over the 520 unfolded classes, with `margin_folded` (each pair's logsumexp) and `top_two_margin` beside it, null with the reason when S got the item right; `ablate_effect` adds `margin_change`; (B2, B3) the forced first divergence read, right after the deciding-row check: S's first, second and third wrong bytes forced to gold through `generate`, then free, and one teacher-forced pass for the count of divergent tokens `sdt`, on the S-wrong items of the ten generation tasks among the 1,200 published items (Y37); (B1, B6) the first-divergence table `rounds/R1/first_errors.jsonl` on `dev` and the 1,200 published items, in the editor's data folder and in the reader's requests; (B5) every entry row carries C by `decode_strict` on `dev` and `check` and `stops_dev`, F's beside it, printed in both results tables; (B7) per tensor of Δ the count of entries within 1e-5 and the count bit-equal (§3.3, §8, §9.2, §15 Y37, §16) | Research pass 2 (`research_pass_2026-11-09.md`) and openings O9 to O12 (`openings_2026-11-09.md`), sources `results/look2_first_errors/tables.json` and `first_errors_published_1200.jsonl`. B4's choice of the unfolded margin: on 19 of the 830 items of the ten generation tasks S gets wrong, its first free-running error is not the first byte whose folded gold rank exceeds 1, and at j* the folded gold probability is above S's byte's on 1 of the 350 (`published:sub_char:010202`), since `generate` takes the unfolded argmax (`modeling_bolmo.py:1406`) and `gold_rank`, `gold_prob` are folded (`bytegraft_score.byte_reads`); recomputed from `twin_S_decode.parquet` on 2026-11-09. B2: the gold byte is S's second choice at j* on 63.7% of the 350 (`tables.json` `at_first_error.all`). B5: Yang et al. 2502.11177, FT-M 1.000 with a stop at the gold length against 0.202 with a natural stop (pass 2). B7: Mukherjee et al. 2505.11711, 68.5% to 96.0% of entries unchanged within 1e-5 after RL (pass 2) |
| C54 | v2.7 addendum (2026-11-09), rules changed before any data: (C1) the deciding-row check also stops the job when any S item has no stored position, since j* comes from those same rows; (Y37) the population of Y37 is the items of the ten generation tasks that F gets right and S gets wrong and whose first wrong byte is not the last gold byte, so at least one byte runs free after the forced one, with its lines unchanged (at least 35% completed with one forced byte, refuted below 15%); (the editor's table) `BOARD_editor.md` shows the strict read on `dev` only (`C_dev`, `C_strict_dev`, `stops_dev`, `stops_dev_F`), and an entry's own `check` reads (`C_check`, `C_strict_check`) stay in `BOARD.md` and the entry rows and leave every file of the editor's data folder, so editors see `check` only through the Ladder (§5.4 rule 3, unchanged); rows of the first-divergence table that hold a drawn `check` word or sentence leave the folder's copy, counted in `mount.json`; (the order) the empty patch, the bases, the deciding-row check's outcome, the keystone list and A1 are written and synced before the look2 comparison, the ieee diagnostic (now 5 items per task by a fixed seed, in a child that loads S alone), O10, the first-divergence table and the unchanged-entry counts of Δ run (§3.3, §8, §9.2, §15 Y37) | The second review, of 119db271f and 0a41ec76a (`review_2026-11-09_c52_c53.md`, C1, C2, C3, U1, U2, N2, N6), and the coordinator's decisions of 2026-11-09. C1: a j* one byte late would move every S-wrong item to no stored position and the check would read "equal". C2: 29 of the 350 items F gets right and S wrong in look2's rows have their first wrong byte at the last gold byte, where forcing it completes the item before any byte runs free, 8.3 points known before the run; 321 remain (recomputed from `results/look2_first_errors/first_errors_published_1200.jsonl` on 2026-11-09). C3: with each entry's C_check on the η grid beside R1.S's, every entry's G_check was readable within ±η, including those the Ladder withholds. U2, measured offline on the throwaway smoke folder (`bank/smoke_8/season_1`), on each row's question line, source and gold: of the table's 1,000 `dev` and 1,000 published rows of the ten generation tasks, round 1's words drop 0 and 0, all five rounds' words 3 (one each in `spell`, `spell_inverse`, `del_char`) and 0 |
| C55 | v2.7 addendum (2026-11-09): opening O13, the parse swap, a stage A read after O10 (§8): on the published items of the ten generation tasks that F gets right and S gets wrong, S read under F's forced-prefix parse and F under S's, at the deciding row, beside each model's own values; Y38 written before data (§15). The identity on items whose two masks are equal stops the job when it fails | The deciding-row check's first reading on the real models (`results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a.json`, `v26.deciding_row_check.parse_differs_S_F`, 2026-11-09, commit `dd22e5473`) counted 332 items whose two deciding parses differ, of the 1,157 items both models were read on (F had no stored position on 43): a count nobody asked for. The parse difference may follow from the skill or carry part of it, and one read of two forwards per item tells which (MISSION rule 2) |
| C56 | v2.7 addendum (2026-11-09): the parse checks (the deciding-row check and the forced parse check of O10) compare bytes and log p only on reads whose bits all agree. A read with a bit disagreement, every one at or below the 0.1-logit line, is "parse differs at a tied bit": counted, its id listed, its byte and |Δ log p| left out of the quantiles and the byte lines. A bit disagreement above the line still makes the outcome "differs". The forced parse check was "recorded only" at its first meeting with the model; this is its first rule | In r1a_2 the forced parse check on S read "differs" from one read: published:sub_char:010028, three forced bytes, a bit at t = 309 with margin 4.1e-5 logits (decide true, cached row false), then byte 109 against 114 (`rounds/R1/stage_a/forced/items.json`, sub_char[30]). The byte differs because the parse differs at a tied bit, and it was counted as a byte disagreement above the margin line. The deciding-row check had 0 such reads on the 1,200 published items Amended the same day (review of 2026-11-09 on O13 to C59, U2): tied reads count as rounding only up to max(3, 0.25% of the reads compared), and with no read left whose bits all agree the outcome is "differs"; the invariant of the deciding-row check reads clean reads only (N3) |
| C57 | v2.7 addendum (2026-11-09): opening O14, the check on `attribution` again at body layers 0, 5 and 10, on the item that decided the last layer, default environment only, 8,192 forwards each, one record per layer (`v26.A18_attribution.layers`); `attribution` is offered only at or above the lowest checked layer from which every checked layer passed, and `attribution.json` says from which layer. Y39 written before data. With a spread of 0.0 the "at least 200 above the spread" condition cannot fail; it stays | A18 read Spearman 0.99978 over 8,191 neurons at layer 15 on dev:del_char:0006 (default), 0.99979 under ieee, top-25 overlap 25, spread 0.0 (r1a_2, `stage_a_attribution.json`). Layer 15 is the easiest layer: one norm and the decoder after it, while editors will use `attribution` at every layer Amended 2026-11-09 (sixth brief, after GPU test run 3 read Y39 "holds" on layers whose own checks were not decidable): Y39 and Y41 read "refuted" when a checked layer whose check is decidable has Spearman below 0.7, else "not decidable at this size" when any checked layer's check is not decidable, else "holds" |
| C58 | v2.7 addendum (2026-11-09): every row of the first-divergence table on the eight editing tasks carries `edit_row`, the first answer byte where the gold departs from a plain copy of the source (for a deletion, the first byte after the deleted span), and `kind`, where S's first wrong byte sits relative to it ("at the first edit row", "starts with an operand", "case of the first letter", "before the edit row, other", "inside or after the edit"; None where S is right), from the prompt, the gold and S's output alone; None on spell, spell_inverse and the two contains tasks. `v26.first_errors` counts the kinds per task for `dev` and the published items. Y40 written before the real item set exists (§15) | Opening O15: on the published items S's first wrong byte is the first edit row on 518 of the 750 S-wrong items of the editing tasks (69.1%; `results/look2_first_errors/failure_kinds.json`) |
| C59 | v2.7 addendum (2026-11-09): `attribution` and `ablate_effect` take `target="gold"` (as before) or `target="margin"`, B4's margin at that row (the gold byte's larger class logit minus the larger class logit of the byte S wrote there); A18 records Spearman for both targets from the same 8,192 ablation forwards (the margin target's attribution is one more backward pass), and `attribution` with the margin target is offered under the same 0.7 rule on its own number, per layer as C57 | The margin is what a patch has to turn at the edit row (O15) |
| C60 | v2.7 addendum (2026-11-09): `ablate_effect` and `attribution` take `rows="deciding"` (as before) or `rows="all"`: every body row up to and including the deciding row, which on Bolmo is every body row of the forward (the body runs on the patches of the forced-prefix parse, the deciding row is the last, and attribution's padding adds no boundary). "all" zeroes the neurons at every such row, exactly what zeroing their down-projection columns does to this forward; `attribution` returns each neuron's sum over those rows of activation × gradient from the same one backward pass, the top 200 (row, neuron, value) triples, and each row's bytes under the parse. A18 and O14 gain the "all" check at layers 0, 5, 10 and 15 on the same item, gold and margin targets from the same forwards, with seconds; the variant is offered per layer and target on its own numbers. Y41 written before data (opening O16) | Both tools acted on one body row, the last patch, while a weight change acts on every row: a neuron that marks the word to delete at the source's row and is read at the deciding row through attention is invisible to both, and it is the part of a circuit an editor most needs to find |
| C61 | v2.7 addendum (2026-11-09), made after the rehearsal's A2 on the miniature set and before any real `dev` data: `copy_effect` also returns each item's margin of C52 at the deciding row before and after the copy (S's parse held fixed, one teacher-forced forward per item), and the copy map records per candidate the mean margin change and the count of items whose margin rose. It keeps both rankings, by gained − lost (as registered) and by mean margin change. Y30 is read on the gained − lost ranking only when at least 50 candidates have a nonzero score; otherwise "not decidable at this size" with the count, and the margin ranking's overlap with the top 50 by ‖Δ(n)‖ is recorded beside it as exploratory; the neuron map then takes the margin ranking and says so | r1a_2's copy map: of 300 candidates on 33 `dev` items, 2 gain an item (L0N7828 from the attribution list, L3N6267 from the ‖Δ(n)‖ list) and 298 score 0, so the top 50 by gained − lost is the tie order and Y30's overlap of 19 is not a reading (`v26.A2_copy_effect`, `neurons_topk/copy_effect.json`) |
| C62 | v2.7 addendum (2026-11-09), before any data on the read: opening O17, the body swap split into attention and MLP. Two reads on the 1,200 published items by `decode`, as A17's reads are made (no results-table entry, no guards), after A3: S with F's body attention tensors only (`self_attn` q, k, v, o, `q_norm`, `k_norm`, and `post_attention_layernorm`), and S with F's body MLP tensors only (gate, up, down, and `post_feedforward_layernorm`); each norm goes with the sublayer whose output it normalises in Bolmo's "reordered_norm" block (`modeling_bolmo.py:310-314`, :346, :353). The record lists each set's tensor names and entry count, asserts the sets disjoint and that with the body tensors in neither (named, put in neither) they are the body part of `M.PARTS`, and holds the per-task table and the realized change on the probe items. Y42 written before data. Adoptions B9 and B10 (verified recall and slope beside every A18 Spearman; the every-row guards) are recorded in the same A18 records and change no offer rule Amended the same day (fifth review, U1): a third read in the same job, S with F's whole body, so each half's gain is shown as a fraction of this job's whole-body gain with their sum beside it; this job's S and whole-body C are recorded with the whole-body C's distance from look2's 42.3, and Y42's registered lines still decide | A3 showed F's body does not work on part of the rows (`v26.A3_position_graft`, the rehearsal); the patch is restricted to MLP neurons, and whether F's gain needs its attention tensors decides whether that restriction holds |
| C63 | v2.7 addendum (2026-11-09), after GPU test run 3 (`e74c15c0c`), before any round: gradient descent on the answer-byte loss cannot change the boundary predictor, `model.local_encoder.boundary_predictor_module.q_proj_layer.weight` and `.k_proj_layer.weight` (2048 × 2048 each, 8,388,608 entries together): its output is a hard boundary decision (`modeling_bolmo.py:401`), the fits pass their own mask, which overwrites it (:759), and the model discards its log probabilities (:1050). Every other tensor of the 263 is on the loss's path (the subword embedding too, since `add_expanded_embeddings` is true and the model expands the byte ids itself, :1043-1048). Every gradient fit (`fit`, `factor_fit` and the resets built on them, `dense_fit`, pruning by gates, the drop-and-grow swap) takes one rule (`bytegraft_fit.no_gradient`): such a tensor's entries keep their start values and the record lists `no_gradient_tensors` with the support entries in each. An entry that cannot train and holds S's value (every reset, any fit from S) is dropped from the patch and from N, with the count dropped; one that holds a written patch's value is kept, untrained, and N counts it. A written patch can change the predictor, since the patch format allows any tensor; round 2's gradient arms are compared on what a gradient can reach, and `round2.json` says so (`gradient_reach`) Amended the same day (sixth review, U1): for every arm fitted by gradient, the selector's candidates leave out the tensors a gradient cannot reach (`bytegraft_fit.unreached`), so the arm spends its whole size on entries it can train; the closed-form keep arms (F's values, no fit) keep every tensor as before; the fit's record names the tensors left out (`left_out_of_candidates`) and asserts that nothing is dropped; a hand-written support that names a predictor entry still follows the drop rule. Noted (N1): inside reached tensors some entries get an exact zero gradient, `byte_embedding` rows 260 to 519 (no input id reaches them) and the subword embedding's rows for ids absent from the batches; with weight decay 0 they keep their start values, no sparse selector reaches them, and in a low-rank factor they are stored numbers that `changed_entries` against N shows | GPU test run 3: `stageB.fit_rows` failed with `KeyError` on the predictor's `k_proj_layer` in `factor_fit`, since the reset patch held a component there and the fit's gradients had no entry for it; `fit` refused the same support with an assertion. The fakes' predictor tensors were never in a support, so no dry run met it |
| C50 | v2.7 addendum: the check on `attribution` ablates every neuron of the layer, one forward each, and takes Spearman(`attribution`, −`logit_change`) over the neurons above the spread of two identical forwards; pass at 0.7 or more with at least 200 such neurons; else the next item, up to three, then "not decidable at this size"; the overlap of the two top-25 lists recorded; A18's items and the copy-effect set come from the ten generation tasks (§3.8, §8, Y34). It replaces C41's 50 neurons | Stage A review C1 (the rule of `6fa43cfdb` not in the code), C2 (0.7 could not fail an attribution that ranks nothing inside the top 25), W1(c) (A18's item was a `contains_char` item); the coordinator's rule change of 2026-11-08, before any data |

### 1.2 Already-done audit

Bolmo, H-Net and CUTE have no prior measurement in this repo. `allenai/OLMo-2-0425-1B` appears in five jobs: `darwin_w0_ext`, `mercator_ontogeny`, `mercator_m2`, `mercator_w0_roster`, `copernicus_b6`, each read at its docstring. They study when weight subspaces form across checkpoints. None scores a skill, a patch or CUTE. Their journals sit under `studies/lineage/` and were not read, under the repo's rule. One useful fact from `studies/next/00_ASSETS.md`: O has 195 public stage-1 checkpoints.

---

## 2. Goal and the wins

### 2.0 The method, v2.6

The method is the LLM editor reasoning about mechanisms, item by item, neuron by neuron (`MISSION.md` item 7). It reads one item that S gets wrong and F gets right. It finds where the two forward passes part. It finds which neurons' outputs flip the answer when patched from F into S. It names what each of those neurons reads and writes. Then it writes the weights, with a reason for every change. Aggregate statistics and gradients are tools the editor may call, or comparisons labelled as such in the results table; neither decides by itself what gets changed. A gradient on one item that points at twenty candidate neurons is a tool; the editor then checks each one by patching. Which use is which is judged case by case, in the open, and written down. Gradient descent on a support the editor chose is a tool; gradient descent on its own is the comparison the editor must beat.

The editor's per-item instruments, in the kernel's helper library (§9.2) under these names:

| instrument | returns |
|---|---|
| `acts(model, item, layer)` | the activations at the down-projection input for one item, all neurons and all positions, and the index of the deciding position |
| `patch(item, layer, neurons, donor="F", host="S")` | the host's run on that item with the donor's activations at those neurons: the output bytes, correct or not, and the gold probability before and after. v2.7: the donor runs under the host's boundary mask, so the donor's rows are the host's patches (review C3) |
| `ablate_effect(item, layer, neurons)` | (`rows="deciding"`, the default, zeroes them at the deciding row alone; `rows="all"` at every body row up to it, what zeroing their columns does, C60; `rows="all_but_first"` rows 1 to the deciding row and `rows="first"` row 0 (BOS) alone, adoption B10; `target="margin"` reports B4's margin change, C59) the exact change when those neurons' outputs are zeroed at the deciding position, with the parse held fixed: the folded gold probability change (`change`), and in float64 the folded gold logit change (`logit_change`, the change of the logsumexp of the gold byte's two class logits) and the log-probability change (`logprob_change`) (v2.7, review W1) |
| `attribution(model, item, layer)` | (`rows="deciding"`, the default, reads the deciding row alone; `rows="all"` sums activation × gradient over every body row up to it and names the rows that carry it, with their bytes, C60, and gives per neuron the cancellation ratio |Σ_r A_r| / Σ_r |A_r| and row 0's share of Σ_r |A_r|, adoption B10; `target="margin"` takes the gradient of B4's margin, C59; each variant offered on its own check) each neuron's activation times the gradient of the folded gold logit with respect to that activation, at the deciding position, from one backward pass through all later layers on that one item, in fp32: the first-order estimate of the logit's drop when the neuron is zeroed. Offered to an editor only when the run's config names a recorded check ≥ 0.7 (§3.8, Y34) |
| `step(item)` | S and F side by side, layer by layer: the cosine of their residual streams at the deciding position, the first layer where they part (cosine below 0.9 in the code), and both final outputs. v2.7: F runs under S's mask, and `parse_differs` says whether the two parses differ (review C7) |
| `copy_effect(layer, neurons, items)` | F's gate-projection row, up-projection row and down-projection column copied into S for those neurons, the items scored by `decode`, the weights restored: per-item correct before and after |
| `write_neuron(layer, n, gate_row=None, up_row=None, down_col=None, reason="")` | sets the slices given and records the reason, which the entry stores; an empty reason is refused |

`attribution` is attribution patching (Syed et al. 2023, arXiv 2310.10348, "a linear approximation to activation patching"): activation × gradient through all later layers, not the field's direct effect, which is the path from a neuron to the logits that skips the later layers. The code at `b217c9cd3` named the function and its records `direct_effect`; `2c9db5965` renamed them (`bytegraft_lib.attribution`, `attribution.json`, `stage_a.json` key `A18_attribution`; §8).

Candidate neurons come from two sources: the copy effect on the copy-effect set (stage A, adoption A2) and the editor's own per-item tracing with the instruments above. The list of neurons ranked by ‖Δ(n)‖ stays in the editor's data folder as a labelled comparison (adoption A2). Each instrument's numbers enter a table only after its known-answer check exists (§8, C35). New ways of using the LLM for this will come as results come in; the plan keeps room and budget for them (§9.7).
Pointer (2026-11-10): the editor's units become neurons, attention heads and rank-1 components of a weight matrix (`HANDOFF.md` §0 (e), `openings_2026-11-10.md` O22).

**First measurements, 2026-11-06, exploratory, 60 published items per task (`results/look_1/`, `JOURNAL.md`).** The instruments reproduce published scores: `ffold` S 26.1, F 57.9 against 26.2, 57.2. The gain is mostly a text-editing skill. By `decode`, word tasks read S 18.7, F 77.7, O 18.3, and character tasks read S 29.3, F 38.8, O 26.0. S and O copy the sentence, and F performs the edit. It is a procedure: F spells words just outside its training list as well as words just inside, 68.0 and 68.0. Word edits need no bytes, and S's body equals O's by hash, so W2 seems far more reachable than this spec first assumed.

**Preliminary measurements, 2026-11-07, exploratory, 100 published items per task from the smoke item-set folder, 1,200 items.** C(S) 23.83 (measured: `look2` metrics, `twin_S.C_decode.C`) and C(F) 54.33 (measured: `look2` metrics, `twin_F.C_decode.C`), a gap of 30.5 points.

### 2.1 The wins, in order

| step | win | how it is read |
|---|---|---|
| W0 | The smallest patch known to add this skill, by any method, on held-out items, with the `SKILL` stamp, and with retained scores beside the dense fit F′ | §10, same shortlist, no extra compute |
| W1 | An agent-written change to the existing weights of the trained model installs the skill its later checkpoint learned, smaller than a gradient fit and than the learned mask at equal accuracy, with ordinary text intact, on held-out items (restated 2026-11-09, adoption B8) | §10 |
| W2 | That patch transfers the skill into a token-level model | §11.1 |
| W3 | The method works on a second skill, IFEval | §11.2 |
| W4 | H-Net's dynamic boundaries enter by the same method | §11.3 |

Along the way every step of the frontier is a result: the smallest patch known for this skill, what coherence adds, and where the skill lives. A headline says "skill" only with the `SKILL` stamp of §10.

### 2.2 What is new, and what is known

Searches found no patch of this kind for a text-editing or character skill, no benchmark for the smallest edit that adds a skill, and no LLM edit with weight access that moves a skill between models. Finding none in searches is not proof. These are the closest works.

| work | what it shows | what we take from it |
|---|---|---|
| ReasonMaxxer 2605.06241 | 688K fitted values, 0.04% of Qwen2.5-1.5B, pass@1 0.233 to 0.482, donor 0.492 | A small fitted patch can install an RL math skill. Recipe for KL with anchor |
| LoTA 2406.16797, LT-SFT 2110.07560, SpIEL 2401.16405 | sparse training at high sparsity | reset and retrain on a mask |
| Diff Pruning 2012.07463, Guo et al. | learned masks 79.4, 80.6 against 75.5 for magnitude at 0.5%, on GLUE | learned masks pick support |
| DARE 2311.03099, TSV 2412.00081, mergekit LoRA extraction | a delta holds much redundancy | scripted selection is strong, so it is the bar |
| LaMDAgent, Self-Developing, AgentPatch | LLMs choose merges with no weight access | near neighbours on the LLM side |
| Weight-Space Programming, Exp 8, HomoHabilis Exp 9 | LLM edits on one model. Exp 9 wrote 27 of 30 facts, one run, ridge-fitted. Follow-ups by 2026-11-07: the Qwen MATH-500 gain is mostly a loop fix, which our E2 measured (`LIT_surgery.md` §8) | what LLMs do well: diagnose, design, check themselves. Edits work on one localized failure; adding a skill is open, and W0 and W1 test it |
| Bolmo §5.2 | full Task Arithmetic lifts IFEval 31.1 to 67.4 with no training | a skill can pass through weights across an interface |
| wsp Track A o60 (mfaseehuddin/wsp, `experiments/llm/results_o60.json`, 2026-11-07; `research_pass_2026-11-09.md` §2) | a Claude Opus agent wrote an exact 1-to-12-digit adder as 10 new layers, 980,273 non-zero weights, into Qwen2.5-0.5B: 27.4% to 100% on 960 hidden problems, perplexity ratio 1.0008, no gradient arm | the nearest prior result: an agent-written weight change that gives a model a capability it lacked. It adds layers, builds a designed algorithm, has no gradient comparison, and its last layer sets the output by itself (wsp `EXPLANATION.md` group 13) |

**W1 restated (adoption B8, 2026-11-09).** wsp Track A o60 makes the sentence "none installs a skill the model did not have" of 2026-11-08 false without qualification. What is still open, and what W1 claims: an agent-written change to the existing weights of a trained model that installs a skill a later checkpoint of the same model learned, smaller than a gradient fit and than the learned mask at equal accuracy, with ordinary text intact.

### 2.3 Working directions

Each direction names what it predicts and the read that moves us to another direction. None of these reads ends anything.

| direction | predicts | read that redirects us |
|---|---|---|
| R-SMALL | a patch far under 1% of the model gives much of the skill | no patch size up to 10⁸ reaches half the gap: Δ does not compress in these bases yet, so lead with masked fit |
| R-LLM | LLM reasoning finds supports search misses | editors match scripted continuation: move the LLM to diagnosis and pruning |
| R-COHERE | editing weights plus gradient beats either alone | all coherence arms equal none: support is the limit, so move budget to selection |
| R-DONOR | Δ helps as a prior | masked fit with no Δ wins everywhere: the results table's "adds" column leads |
| R-BODY | the skill lives in the body, so it can move to O | the swap map puts it in the encoder or decoder: open a track for edits there, and redesign the transfer |
| R-RATE | the body lacks letter access, and a finer parse gives it | forced per-byte parse leaves S flat: the parse is not the limit, so read the decoder |
| R-PROCEDURE | the patch teaches a procedure, not listed words | published words move, fresh words do not: run a rote track and a procedure track |
| R-ARTIFACT | a gain is real | it fades under replay, against its comparisons or on held-out reads: fix the instrument, keep the lesson |
| R-CIRCUIT | the skill is a circuit through existing neurons, late in the body, with input rows and output columns retuned (§2.4) | random neurons of the same count match top-‖Δ(n)‖ at every patch size, or the layer map is flat: the change is diffuse here, so lead with masked fit and read the slices on its support |

### 2.4 Working hypothesis: the skill is a circuit of existing neurons

Taken from the essay (§0) and from `studies/already-clean/THEORIES.md` Theory A, and written here so it can lose. Stage 2 did not grow new neurons for the editing procedure. It retuned the input rows (gate-projection rows of later layers) and output columns (down-projection columns) of neurons S already has, late in the body, whose jobs sit near the skill: quoted strings, instruction words, letters, copying. One neuron is 3H = 6,144 numbers, so a patch of 10⁵ numbers is 16 neurons, 10⁶ is 163 and 10⁷ is 1,628, 1.2% of 131,072.

| id | prediction | read | refuted by |
|---|---|---|---|
| H1 | neuron copy from F by top ‖Δ(n)‖ reaches half the gap by 10⁷ and beats random neurons of the same count at every patch size | accuracy against neurons kept, §8 stage A item 7 | random neurons of the same count, scaled to the same realized change (§3.8), match within 2 paired SE at every patch size |
| H2 | the last k body layers from F reach half the gap at k ≤ 6 of 16 | layer map, stage A item 9 | k must reach 12 or more, or single layers and last-k are both flat |
| H3 | at S50, gate-projection rows alone or down-projection columns alone give at least 60% of the whole-neuron gain at a third of N | accuracy with one slice kept, stage A item 10 | no slice reaches 60% |
| H4 | the 50 neurons that give the most gain have jobs on S adjacent to the skill | reader run R-A on the neuron map, §9.2 | the reader names unrelated jobs for most of the top 50, against the same count of neurons drawn uniformly from all 131,072 body neurons, unresolved counted as unresolved (adoption A12); a reading that holds with neuron identities shuffled came from priors |

A refuted row is a lesson, not a stop: it moves the lead to masked fit on a learned support and reads the slices there. Every row is exploratory until a held-out read.

Two readings stand against "late" before any functional test (openings O2 and O3): the weight change per neuron is largest in layers 0 and 15, and zeroing the output columns of the 300 most-changed late neurons cost F only 5.42 points (measured: `look2` metrics, `R1_defect.300.drop`). One reading is for the body in general: S with F's body reaches 42.3, 61% of the gap (measured: `look2` metrics, `twin_swap_body.C_decode.C`, as read in opening O1; the key name follows `STATES_TWIN` in `bytegraft_look2.py`). The state of H1 is: the skill is mostly in the body, its depth is unknown, and the byte interface carries a share the plan did not weigh. The layer map with opening O2's entries, the swap map with opening O1's entry, the DARE sample (adoption A17) and the gate-row ablation (adoption A6) decide, before any editor runs.

---

## 3. The fixed scoreboard

The benchmark stays fixed inside a set of rounds. Methods change freely.

### 3.1 Objects and pins

| key | repo | revision |
|---|---|---|
| S, recipient | `allenai/Bolmo-1B-Stage1` | `c5ac3c1b61f925518a1e5dbb4ea4ee67f38f1050` |
| F, donor | `allenai/Bolmo-1B` | `452690a8cfab1dd1ec27b74f2667632f17a21b46` |
| O, token-level model | `allenai/OLMo-2-0425-1B` | `a1847dff35000b4271fa70afc5db10fd29fedbdf` |
| tokenizer | `allenai/dolma2-tokenizer` | `5292e5d6c0f40b67cc765fe41bec991cf4345b5c` |
| eval | `bminixhofer/olmes` | `b501f11170b8dff82ce96761be05d16fdf87b993` |
| CUTE | `leukas/cute` `34e3d23`; generators `Leukas/CUTE` `4238eaa301abb698d8850f42297564362d4e9032` | |
| EXECUTE | `benjamin/execute` | `8b1170d` |
| Lambada | `EleutherAI/lambada_openai` | `900124b` |
| training text | `allenai/bolmo_mix` | `5ce37de09e1e755396e720eec16a8c7d3820e2ad` |
| word list | dwyl `words_alpha.txt` | `20f5cc9b3f0ccc8ce45d814c532b7c2031bba31c` |
| sentences | `roneneldan/TinyStories`, `train` split | fixed at pre-registration 1 |
| baselines | `BrickleRex/dghard` `a90ba14` | |
| H-Net models | `cartesia-ai/hnet_2stage_XL`, `_chinese`, `_code` | `c56e23e0`, `01db28db`, `3787f873` |
| 7B recipient, `hnetroom` only | `allenai/Bolmo-7B-Stage1` | `36da4529` |
| H-Net code | `goombalab/hnet` | fixed at pre-registration 1 |
| core code | `allenai/bolmo-core` | `2d8178b` |

ARC, MMLU and HellaSwag dataset shas are written to `bank/manifest.json` at pre-registration 1.

Environment: Python 3.12 on the AMI, transformers 4.57.3, torch 2.8.x, xlstm 2.0.5, `mlstm_kernels` 2.0.2, numpy below 2, datasets 3.x, lm_eval 0.4.3 (measured: `results/smoke_env_1/metrics.json`, `env`: Python 3.12.3, torch 2.8.0+cu128, numpy 1.26.4, datasets 3.6.0). F32, `sdpa`, batch 1 for all reads, since batch composition changes Bolmo's logits (`RESEARCH_bolmo.md` Q5). 1B body: 176 tensors, 16 layers, H 2048, I 8192, 131,072 neurons. macOS treats `S/` and `s/` as one folder, so local paths use `stage1_1b`, `final_1b`, `token_1b`.

### 3.2 The patch

A patch is two files: `patch.json`, an ordered list of ops holding names and integers only, and `patch.safetensors`, with values F32 and indices integer. `idx` may be an integer array in `patch.safetensors`, and it does not count in N. It applies to S alone, with no donor present.

| op | meaning | stored numbers N |
|---|---|---|
| `sparse(tensor, idx, values)` | set these entries; `len(values) == len(idx)` | k |
| `lowrank(tensor, U, V)` | add U Vᵀ | (m + n)·r |
| `repeat(i, j)` | run body layer i again after body layer j, tool class "structure". `apply` returns the weights plus a `layer_order` list, and the hash covers both. Accepted after job J5a `repeat`: `decode` and `joint` run with a separate cache slot for the second pass, and with that pass skipped they equal S by logits. In a patch with `repeat`, dose scales the numeric ops only, the shuffled patch draws (i, j) at random, and `carry` reads `n/a` | 2 |

Each op names its own arrays, and each key is used once. N is the sum over ops. `tensor` must be one of S's 263 keys. Gains and scalars are `sparse`. One whole neuron is 3H = 6,144 values. **Primary size unit: N, F32 stored numbers.** Reported beside it: changed entries after the cast, neurons touched, Frobenius norm, tensors touched, and bits with indices at LoTA's 40 bits per value.

`apply(S, patch)` is one named function, on CPU with 1 thread, and hashes after the cast. Replay is `apply`, so `lowrank` products are stable across instance types.

Registered failing inputs for the validator, each must be refused or read as stated: one value over cap; `0.01·Δ` counts as all entries; any op naming a donor; a key shared by two ops; numbers inside `patch.json`; `values` of length 1 with long `idx`; F64 arrays; a tensor outside the 263 keys. `apply(S, empty)` equals S by hash.

### 3.3 The score

```
C(p) = mean over the 12 CUTE tasks of percent correct by decode
gap  = C(F) − C(S)
G(p) = C(p) − C(S)
```

Tasks: the 7 character tasks and 5 word tasks. `orth` and `sem` are dropped, since they are not rule-computed. Published few-shot blocks and formats are kept (`RESEARCH_bolmo.md` Q3). The prompt is BOS plus context, as in OLMES.

Every table that prints C or G prints G per task beside it, in every round and in every file the editor and the reader see (opening O4). F's gain sits in the word tasks: `del_word` 11 to 72, `ins_word` 7 to 69, `sub_word` 12 to 92, `swap_word` 1 to 53, against `swap_char` 0 to 1 (measured: `look2` metrics, `twin_S.C_decode.tasks`, `twin_F.C_decode.tasks`). A patch that installs one word task completely is a result even when the mean moves little.

| scorer | definition | use |
|---|---|---|
| `decode(item)` | `generate` with `do_sample=False`, `max_new_tokens = L + 8`, L the gold length in bytes, and a `StoppingCriteria` on the id list. It stops when `len − 2 ≥ L`, or when the last id is below 4. The stop runs at the end of each loop, on folded ids, so classes 0, 2, 3 and their boundary forms end the item before the next forward. The asserts at `modeling_bolmo.py:1349` and `tokenization_bolmo.py:235` are not reached. `decode` ends with `free_inference_cache()` on the local encoder and decoder. Correct if L bytes are generated and equal gold. Fewer than L is incorrect. Each item saves `stop` in {`L`, `eos`, `special:<id>`} | `dev`, `check`, `sealed` |
| `decode_strict(item)` | the same at L + 1, or L + 2 on the 10 spaced tasks, which close with ` "`, requiring the closing quote. Copying the word scores 18.6% on published `del_char`, and this read detects that copying | saved beside `decode` |
| `decode_tf(item)` | teacher forced: one forward on context plus gold through the model's own parse, correct when the folded argmax equals gold at every answer position and no stop class wins earlier. It was to score `dev` once the agreement check G-TWIN (§7) passed. Cancelled on 2026-11-07: it scored 0 on every task on every state, and the agreement check failed (measured: `look2` metrics, `twin_S.same.C_tf.C` 0.0, `G_TWIN.pass` false). The zero came from a parse bug in `decode_tf` (the last prompt byte's boundary was never set), found and fixed in commit `948262231` (`instruments_2026-11-08.md`); the fixed scorer has not run on the real model. Until a rerun of the agreement check passes, `decode` scores `dev`, editor reads and stage A screens | cancelled until a rerun passes |
| `token_decode(item)` | same event on O through HF generate, comparing the first L bytes through the token-to-bytes map, not `tokenizer.decode` | O, W2 |
| `fold(item)` | OLMES path, published metric. Reads one bit of its target | reproduction and the retained battery |
| `ffold(item, mask)` | our own folded read on `forward(boundary_mask=mask)`. The OLMES path takes no mask, and `generate` ignores `boundary_mask` | oracle and forced-parse reads |
| `joint(text)` | L = −Σ log2 softmax(logits[t])[x_{t+1} + 260·z_{t+1}], all 520 classes, no fold. x is the model id, byte + 4. Here L is the loss in bits, not the gold length | bits per byte, data contract |

`decode` is a different event from `fold`: free-running and causal against teacher-forced with one bit of its target. Round 1 reads both on the same items.

Every results table prints C by `decode_strict` beside C by `decode` on `dev` and `check`, and `stops_dev`, the share of an entry's `decode`-correct `dev` items whose bytes after the answer stop (the closing bytes or a stop class), with F's beside it (C52, adoption B5). The editor's table shows the `dev` columns only (C54): an entry's own `check` reads stay in `BOARD.md` and the entry rows, since editors see `check` only through the Ladder (§5.4 rule 3). `decode` ends at the gold length, so a patch that writes the gold bytes and keeps writing scores right by it; Yang et al. 2502.11177 measured FT-M at 1.000 with a stop at the gold length against 0.202 with a natural stop (Llama-3-8B, Table 6; research pass 2). The strict read costs no generation: `decode_both` generates gold plus its closing bytes once and gives both reads.

### 3.4 Item sets

Fresh sets follow `RESEARCH_bolmo.md` Q4 recipe steps 1 to 8, with `sorted(set(word))` and a seed held outside the kernel.

- **Words.** Pool 26,698 after recipe step 1, lengths 4 to 14: 26,035, of which 25,801 can serve `swap_char`, which needs two letters that occur once. The 7 character tasks share one word list per set, and the 5 word tasks share one sentence list per set.
- **Histogram.** Length-4 share is fixed at 12%, with other test shares scaled up, since length 4 has 898 usable words. Mean length moves from about 6.0 to 6.4. References are rescored on the same items, so pairs stay fair. Lengths under 4 are excluded.
- **Word tasks.** Fresh sentences from TinyStories `train`, same filters, excluding the 133,409 training and 1,000 test sentences. Inserted words stay in CUTE's top-1,000 list, as the generator does.
- **Builder.** It asserts supply per length per set. A request over supply raises. That is its failing input.

| set | words and sentences | items | access | drawn |
|---|---|---|---|---|
| `dev` | 100 each | 1,200 | content visible | once per set of rounds |
| `check` | 200 each | 2,400 | rounded totals only, 3 calls per LLM run. A prepared file per round, read by the scorer through `--check-s3`, so no seed that could derive `sealed` reaches an editor instance | fresh every round |
| `sealed` | 500 each | 6,000 | none, scored once | fresh for every set of rounds, separate bucket |
| `sealed_w0` | 250 each | 3,000 | none, scored once after round 3, W0 only (§10) | fresh for every set of rounds, separate bucket |
| `probe` | 6 items per task plus 24 ordinary passages, 96 in all | 96 | content visible | once, never changed |
| published | | 14,000 | reproduction and rote reads | fixed |

Each set of rounds uses 1,850 words, since `dev` is redrawn and `sealed_w0` is added. Four sets of rounds use 7,400 and fit at these shares, with length 4 at 888 of its 898 usable words. A fifth takes its length-4 and length-5 words from the stated extension. When the pool runs low, a (word, task) pair can stay fresh on `check`, since editors never see `check` items. The stated extension is 273,801 dictionary words outside the unigram list.

**Token count.** 882 of the 888 published test words of length 4 to 14 are one Dolma2 token. Only 104 of about 26,000 fresh words are, at about 2.45 tokens per word. Every character score prints split by token count, with the character mean, the word mean, and C with both Yes/No tasks adjusted, since Yes/No at chance gives 8.3 points of C.

Bootstraps resample words and sentences, with all of a word's tasks together. Round 1 measures the SE this costs. If it exceeds 25%, `check` rises to 250.

### 3.5 Reference columns

| reference | what it is | when read |
|---|---|---|
| S, F, current best, top 3 challengers | rescored on every `check` | every round |
| `scalar` | the top 20 entries of `lm_head` and `model.norm` by gradient on `dev`, 3 doses per sign, best on `dev`, N = 1 | round 1 |
| `row` | for `Y`, `N`, space and `"`, the class row and its boundary form in `lm_head`, about 4,096 values each, fit by `fit` defaults on that support. There is no bias term, so this is the cheapest patch that learns only the answer format | round 1 |
| gains-only | best fit of RMSNorm gains at equal or smaller N (K17) | round 1, then each cap |
| random mask | same N, random support, then the same fit | top 5 per family |
| shuffled patch | the realized delta shuffled within each tensor, same support, same norm. For `lowrank`, U and V entries shuffled within each column | top 5 per family |
| dose | θ(α) = S + α(apply(S, p) − S), cast last, α in {0, 0.25, 0.5, 0.75, 1}. α = 0 equals S by hash | top 5 per family, on `dev` |

### 3.6 Guards and held-out reads

Never selected on. Read on entries that reach `check`.

| read | detail | what it tells us |
|---|---|---|
| retained battery | `arc:rc::olmes:full`, `mmlu:rc::olmes`, `hellaswag:rc::olmes:full`, `lambada`, by `fold`. One permutation per task from seed 20261105, stratified by subtask. The first 300 are the round read, the first 2,000 the held-out read, the next 100 `guard_proxy` | did the patch cost other skills, against S |
| Lambada by `decode` | same items | free generation, which `fold` does not read |
| parse agreement | predictor against head parse on ordinary text | a head patch can move the parse with `fold` unchanged |
| EXECUTE English | split `eng`, 12 tasks evenly, by `decode`. One fixed 500 for round reads, a second unread 500 for the held-out job. This is a second few-shot set on the same format, and part of its words are CUTE or training words | does the gain hold on a second set |
| `_rand` strata | fresh consonant strings of length ≥ 5, under 1% covered by training, on the 7 character tasks evenly, with few-shot blocks from `leukas/cute` rows. One fixed 500 for round reads, a second unread 500 for the held-out job | letter skill on strings outside any word list |
| published CUTE by `decode` | S, F, picks, same 12 tasks | rote or procedure |
| coherence measures | variance ratio per layer, realized against intended change, KL to S on ordinary text, off-language signature | is the merge holding together |

Editors see `guard_proxy` only. Guards stay held out.

### 3.7 Patch sizes and the cap

Patch sizes: N in {1, 3.16} × 10^k, from 10³ to 10⁸. **S50** is the smallest patch size where the best class `N` entry reaches G ≥ 0.5·gap on `check`. The ratio is G/gap at that size. **P0** is that entry: largest G on `check`, then smallest N, then entry id. After round 2, each cap has its own P0: that round's winner at that cap.

| read | next step |
|---|---|
| ratio at most 0.75 | S50 is the cap |
| ratio above 0.75 | step down one patch size, so there is room above P0 |
| S50 at 10³ | extend to 316 and 100 once |
| no patch size reaches half | cap at 10⁸ and lead with fit-based entries, reporting the best fraction reached |
| a selector has no legal patch at a size | skip it, and report. Singular components rank by σ² per stored number |

W1 reads two caps: S50 and S50/10. At the start of each set of rounds, S50 is recomputed from class `N` entries only and fixed before the round's data is seen.

### 3.8 Gradient attributions and random comparisons, v2.6

Source for both rules: the user's own most recent study, `studies/next/20_ABSTRACT.md` in the main repository (branch `clean-neurons`, commit `dd0556111`), adoptions A18 and A19.

**Every gradient attribution runs in fp32** (adoption A18). This covers `attribution`, any gradient-times-activation read, and any first-order screen: the gradient-Δ selector of stage A item 7, `scalar`'s gradient ranking, the candidate screen of the copy-effect map. In that study the same first-order instrument ranked 284 zero ablations at Spearman 0.960 in fp32 and 0.100 in bf16, and nothing in its output showed the difference. Fits keep BF16 gradients (§16: cosine 0.998 against F32 on the whole body); this rule is about rankings.

**The deciding row, v2.7 addendum (C51; the coordinator's decision of 2026-11-09, before any round-1 data).** For one item, the deciding offset j* is S's first wrong answer byte under `decode`, the item's `first_error` on S. It is a property of the item fixed by S, the same for every state read on that item, so rows stay paired across states. When S gets the item right, j* is the first gold byte that is not a space (C49's byte). The deciding row is the body row that predicts gold byte j*, with the model fed the prompt plus gold[:j*], teacher-forced, on the parse `generate` builds for that model: the predictor's boundaries up to C-2, the forced step's class at the last prompt byte C-1, and at each answer byte i < j* the class the row before prefers of that byte's two classes, which is what `generate`'s argmax carries when it writes gold byte i. For j* = 1 on a spaced gold this is C49's read. The parse is built in plain forwards to a fixed point: row t-1 reads only the bytes and bits up to t-1 (Bolmo pools the encoder state at each boundary byte and each byte reads the last patch that ends at or before it, `modeling_bolmo.py:680-692, 856-861`), so each pass fixes at least one more position and the fixed point is reached in at most j* + 1 passes. For S on an item it got wrong at j*, the boundaries up to that position are S's own `decode` boundaries (S wrote gold[:j*]), which the deciding-row check compares. Every per-item instrument uses this row by default: `acts`, `patch` (its gold probability at j*), `ablate_effect`, `attribution`, `step`, `realized_change`, the deciding-row check, A18 and the A2 screen. Each also takes `offset=`, any answer position j in [0, L), to read the row that predicts gold byte j, teacher-forced on gold[:j]; out of range raises. Records carry `deciding_offset` (j*), `deciding_gold_byte` and `deciding_rule` ("S's first wrong byte", "first gold byte that is not a space; S right", or "offset given"). j* comes from S's `decode` row of the item: in the round job from the rows already read (R1.S on `dev`, S on the 1,200 published items), passed to the library by `known_s_rows`; in the editor's kernel the library decodes the item under S once and keeps the result by item id, text and S's state root, so an item built by `gen_items` works too. One function, `_s_first_error`, owns the value. The measurement behind it (`JOURNAL.md` 2026-11-09): of the 350 published items in the ten generation tasks that F gets right and S wrong, S's first error is at C49's byte on 127 (36.3%); on the other 223, C49's row reads a byte S already ranks first. Known answers on the fakes: where j* is C49's byte, C51's input, parse and logits are C49's (C49's code kept in the core dry run as the reference; j* off by one fails); on a fake whose S writes the first byte right and the second wrong, the deciding row reads the second byte, where S picks its wrong byte, F the gold, the two part at the skill layer and F's skill neurons hold the gold logit, while C49's byte shows no difference (registered failing input); the forced-prefix parse equals the fake `generate`'s own boundaries over the prefix and a forced `generate`'s; `offset=` at j* equals the default; S's first error is not reused under another state root.

*Superseded on the choice of byte by C51 (2026-11-09); the parse construction below stands, carried to every answer byte.* **The deciding row, v2.7 addendum (C49; the coordinator's decision of 2026-11-08, before any round-1 data; stage A review W1).** The deciding row is the body row that predicts the first byte of the gold that is not a space. `olmes_answer` puts a space before every answer but Yes and No, so on 10 of the 12 tasks the gold's first byte is that space; S and F both write it (look2's F wrote it first on 1,000 of 1,000 such items, `twin_F_decode.parquet`), and the row that predicts it says nothing about the skill. When the gold begins with a space, the model is fed the prompt plus that space, teacher-forced by one byte, and the deciding row is found from that extended input as `_decide` finds it for the prompt's last byte, on the parse `generate` builds: the predictor's boundaries up to C-2, the forced step's class at the last prompt byte C-1, and at the space the class that row C-1 prefers of the space's two, which is the boundary bit of `generate`'s argmax whenever it writes the space. The bit at C-1 stays the forced step's: the predictor's own bit there, which looks ahead to the space, differs from it on about half the prompts of the dry run's fakes, and `generate` never uses it. Every per-item instrument uses this row: `acts`, `patch` (its gold probability at the deciding offset), `ablate_effect`, `attribution`, `step`, `realized_change` (residual change and KL at this row) and the deciding-row check; `local_kl` reads every prompt position and names no deciding position. Each record carries `deciding_offset` (0 or 1) and `deciding_gold_byte`. Known answers on the fakes: a gold " Q" reads offset 1 and gives the input, parse and logits of the gold "Q" on the prompt plus " ", on a prompt where the fake's predictor puts the same bit at C-1 as the forced step; where the two differ, the bit at C-1 is the forced step's, as the fake's `generate` builds it; the old rule (the row after the prompt, gold byte 0) is registered as a failing input.

**The check on `attribution`, v2.7 addendum (C50; the coordinator's rule change of 2026-11-08, before any data; stage A review C1, C2, W1(c)).** Before `attribution` is offered to an editor, its known-answer check runs on the real model. It replaces the 50-neuron construction of C41 and the rule of `6fa43cfdb`:
- Items, model and layer: the copy-effect set's items in order, on F, at the last body layer (15). The copy-effect set comes from the ten generation tasks only, never `contains_char` or `contains_word`, with F right and S wrong.
- Exact change: `ablate_effect` zeroes each neuron of the layer alone at the deciding row (C51), with the parse held fixed, one forward per neuron on one parse, batch 1 as every read (8,192 forwards per item); every `logit_change` (the change of the folded gold logit, the logsumexp of the gold byte's two class logits, after minus before) is recorded in float64.
- Resolution: the spread of the folded gold logit between two identical forwards. A neuron counts when its \|`logit_change`\| is above that spread.
- The check: Spearman(`attribution`, −`logit_change`) over the neurons above the spread. `attribution` estimates the drop of the logit under zeroing, which is −`logit_change`, so a working instrument reads near +1. Pass: a Spearman of 0.7 or more with at least 200 neurons above the spread.
- Fewer than 200 above the spread: that item cannot decide, and the read moves to the next item, up to three. If none of the three has 200, the check reads "not decidable at this size", `attribution` is not offered, and the counts above the spread on each item read are the lesson line.
- Recorded beside it: the overlap of the 25 neurons of largest \|`attribution`\| with the 25 of largest \|`logit_change`\|; the Spearman of `attribution` against the probability change, for reference; every per-neuron list, whole, in `rounds/R1/stage_a/attribution/`.
- Environment: each read runs in a process of its own with the default environment; the last item read is read again with `TRITON_F32_DEFAULT=ieee`, since the mLSTM kernels' `tl.dot` takes TF32 by default (review U2), with the Spearman of the two `attribution` vectors over all 8,192 neurons of the layer. The default environment decides, since editors run in it.
- Target (C59): `attribution` and `ablate_effect` read the folded gold logit (`target="gold"`, the default) or B4's margin at the row (`target="margin"`), which raises where S wrote no wrong byte there; A18 checks both from the same ablation forwards, and each target is offered on its own Spearman.
- Use: `attribution` reaches an editor only when that editor run's config names the recorded check that offered it (`attribution.json` in the editor's data folder): the TOOLS text lists it only then, and the function refuses to run without that record (review C2), and below the record's `offered_from_layer` (C57). The library holds no second, unchecked path; only the A18 child process runs with `attribution_check_read` set (stage A review N3).

*Review of 2026-11-09 (U3, N5).* Every `realized_change` record carries `same_parse_share` (items whose parse θ keeps over items) and each item's j* (`deciding_offset_per_item`); a dose at which no item keeps the parse on both sides is recorded as not matched with the reason `no_item_keeps_both_parses`, its score does not count, and the job goes on.

**Random comparisons are matched on realized change** (adoption A19). Wherever this file compares a patch with random neurons of the same count or of the same weight norm (H1's comparison, adoptions A4, A6, A13 and A17, adoption A5's random direction of the same norm, the R1 defect's comparison), the comparison is matched on realized change instead. Every entry records its realized change through `realized_change`, over a fixed item set named in the record, beside KL(S ‖ θ) at the same positions. A random comparison patch is scaled by a dose α (§3.5) until its realized change equals the real patch's within 5%, in at most 8 reads, and only then does its score count; α above 1 is allowed and recorded; a comparison left outside the 5% band is recorded as not matched, and its score does not count. The unscaled score is kept beside it. v2.7 (review C7): an item whose deciding parse under θ differs from S's has a different patch at the deciding position, so its residual change mixes a parse change with a residual change. `realized_change` and `step` count such items in `parse_differs`; the residual means run over the items whose parse θ keeps (`items_same_parse`); KL runs over all items. At each dose the two sides of the dose match are averaged over one item set, the items whose parse both the patch and the comparison at that dose keep, with their count recorded (`items_both`; stage A review C4). In that study a random direction with the same weight norm as a neuron's own write moved the residual stream 1.3 to 2.5 times more, in every layer tested, and one of its claims did not count because of it (Y35 asks the same of Bolmo).

---

## 4. Methods, chains and the results table

### 4.1 Method contract

```
method(model_state, cap, budget, split_access) -> patch, record
```

A method can be an LLM editor, a script, a gradient fit, or a chain. A chain feeds each output to the next step: for example `llm_pick > masked_fit > llm_prune > gain_repair`. Every step goes through one accounting step, which measures its size and compute, and writes one record.

### 4.2 Classes

Computed from `board.jsonl` and `parents`. An entry with a missing parent is refused.

| class | rule | side |
|---|---|---|
| `N` | no LLM step, no ancestor with one, and a recipe fixed at `bytegraft-nonllm-<k>`. Script-chosen hyperparameters are allowed | W1's non-LLM side |
| `L` | any LLM-written or LLM-selected step, or any such ancestor | W1's LLM side |
| `R` | a script with no LLM step and no LLM ancestor, written after reading an LLM record | its own column, stamp `R-BAR` when D also holds against it |

Each script entry stores its recipe's git blob hash. A script whose hash is in the tag and whose ancestors are all class `N` reads `N`. Any other script with no LLM ancestor reads `R`. Rounds 1 and 2 run before the tag, and their recipes enter its tree. Failing inputs: ddmin on an `L` patch reads `L`; a replay from an editor's record reads `R`; a fixed recipe with an `R` parent reads `R`.

### 4.3 The results table

`BOARD.md` is generated from `board.jsonl`, one row per entry, and is never edited by hand.

| field | content |
|---|---|
| id, round, parents, class | lineage |
| chain, tools, family | steps, tool classes (LLM-written, LLM-selected, closed-form, gradient, structure) and family: tool-class set plus support selector |
| N, changed entries, norm | size |
| G on `dev`, G on `check`, `dev` to `check` drop | score |
| per-task gains, retained, Lambada `decode`, EXECUTE, `_rand`, parse, coherence measures | guards |
| `carry` | cos²(P, Δ restricted to P's support). For `lowrank`, computed on the expanded matrix. "carries" needs `carry` above 0.5 and above the same read on a within-tensor shuffled Δ, else "adds". `mask ⊙ Δ` reads 1, and a fit with no Δ on a random mask reads at the shuffled level |
| GPU-s, tokens, dollars | compute |
| break rate on `check`; KL(S ‖ θ) at the prompt positions of `dev` beside the loss on D_o (adoption A8) | what the patch broke, and its off-target change near the task and on ordinary text. Break rate is read at every `check` call and, on `dev`, at every `dev` scoring |
| realized change (adoption A19, §3.8) | the mean norm of the residual-stream change at the deciding positions, from `realized_change`, over the items whose parse θ keeps, with `parse_differs`, the count of the others (v2.7, review C7); and KL(S ‖ θ) at those positions, over all items |
| tool-use record (adoption A10) | per editor run, the count of calls to each helper (`top_contexts`, `copy_effect`, `patch`, `ablate_effect`, `acts` and the rest, from `tool_use.jsonl`). v2.7 (review C4): `read_share` is the share of the committed support's neurons named in a call to a naming tool (`top_contexts`, `copy_effect`, `patch`, `ablate_effect`) before the commit. `acts` reads a whole layer and names no neuron, so its share is reported separately and never enters `read_share` |
| wall-clock seconds and dollars (adoption A14) | from the run's start to each commit, for LLM-written and fitted entries alike |
| largest-entry count (adoption A15) | how many of S's 100 largest-magnitude entries over the body tensors fall inside the support. A support that holds one carries the editor's reason for it |
| reasons | the rows of `patch_reasons.jsonl` that `write_neuron` wrote for the standing commit's support neurons |
| `unexplained`, v2.7 | the standing commit's support neurons that have no reason row, listed, with their count (review C6) |
| `changed_outside_neurons`, v2.7 | the tensors the patch changes outside the body MLPs (attention, norms, head, encoder, decoder, predictor), listed; such changes have no neuron and so no reason row (review C6) |
| tried, happened | generated from data |

### 4.4 The archive

Keep every patch. One slot per family on the frontier, so a strong family does not push out a different one. Track size against score as a frontier. Parents for the next round are drawn from it.

---

## 5. The iteration loop

### 5.1 One round

| step | what happens | output |
|---|---|---|
| Research pass | `MISSION.md` item 9: LLM agents editing or writing weights, neuron-level circuit methods, skill transfer between checkpoints, model merging and grafting, byte-level language models, and the terms the last pass turned up (`LIT_surgery.md` "Terms the field uses"). Full text of anything close. One Claude Code subagent on Opus does it; Fable reads the table and decides what to adopt | `research_pass_<date>.md`; rows added to `LIT_surgery.md` §9 with what we adopt and the test that would show the adoption helped |
| Plan | Read the results table, lessons, the research pass and the top of `IDEAS.md`. List entries, each with a prediction. Name a test entry for the leading lesson | `rounds/Rk/PLAN.md` |
| Run | Fresh `check`. Offline run, then a smoke job | `events.jsonl`, samples |
| Read | Results table updated. References rescored. `check` reads counted. Old lesson rows get `status` | `BOARD.md` |
| Diagnose | Each shortfall group gets a lesson row with evidence and a predicted effect | `lessons.jsonl` |
| Next | Lessons become entries. New ideas go on top of `IDEAS.md` | next `PLAN.md` |

### 5.2 Lessons are tested predictions

`lessons.jsonl` has one row per question.

```
{id, round, entries[], cause_tag, evidence[{file, key}], claim,
 predicted_effect{metric, value, interval}, test_entry, status}
```

A shortfall is an entry whose `PLAN.md` prediction missed. A shortfall group is the shortfalls of one family. A script validates at each round boundary: every evidence pointer resolves to a saved artifact; every shortfall group has a row; `PLAN.md` names a `test_entry` for the leading row, which is the row with the largest predicted effect per GPU-s; after the next read, `status` becomes `landed` or `missed`, computed from `metric` and `interval`. A missed prediction is a good day: it means the model of the problem just improved.

Lesson hit rate is reported each round. A round where no prediction missed and no new cause tag appeared shows the plan was too narrow, so the next round doubles the long-shot share, taken from exploit.

Cause tags, with the evidence each uses:

| cause | evidence |
|---|---|
| size too small | same chain at ×3 N |
| support wrong | off-support gradient norm at the final patch |
| values wrong | on-support gradient norm at the end of the fit |
| junction broken | per-layer ‖h_patch − h_S‖ on `probe`, coherence measures |
| skill lives elsewhere | swap map, gradient share by part, `neurons.npz` |
| learned format | per-task gains, first-error position, `_rand`, `decode_strict` |
| learned listed words | word rank, `in_fit` flag, published stratum |
| retention cost | retained battery, KL to S |
| instrument | three-number readouts, `dev` to `check` drop |
| budget too short | `dev` at each commit against cumulative GPU-s |
| wasted reads | `cells.parquet` |

New tags are welcome.

### 5.3 Budget split

| share | use |
|---|---|
| 40% | exploit: best entry, new fit, tighter size |
| 30% | combine: unions, learned masks over unions, chains across families |
| 20% | long shots: an unused family or operation |
| 10% | measure: fresh set, parents, comparison patches (random masks, shuffled patches), replay |

These shares start at round 6. Rounds 1 to 5 follow §8 and `RESEARCH_methods.md`. Each set of rounds compares yield per share and revises them. Before each round the remaining cost is projected, and what would be cut is written first.

### 5.4 Keeping the scoreboard honest over many rounds

1. Fresh `check` each round.
2. **Promotion.** The selection-round read does not count. The top 3 challengers are rescored on each new `check`. Disjoint fresh sets pool, and a challenger becomes the new best at pooled z ≥ 2.6.
3. **Numbers shown to editors** use the Ladder mechanism (Blum and Hardt, 1502.04585), with η = 2 × SE and SE = 100·√(d/n) times the ratio of clustered to plain SE measured in round 1, where d is the discordance between current best and top challenger and n the items in `check`. This formula is pre-registered, and its inputs are recomputed each round. Pooled z uses the same ratio. Per-task totals are rounded to 5 points.
4. Item-level `check` results stay out of notes and out of the editor's data folder.
5. Log the number of candidates read per round. Print E[max] × SE beside each new best.
6. Report start and current patch on items no selection touched.
7. Only numbers scored once on a held-out set are quotable as confirmed. Everything else is labelled exploratory.

### 5.5 Sets of rounds and spending pauses

A set of rounds has one list of caps, one `dev` and one held-out set. It closes after 5 rounds. From the second set on it closes sooner when a challenger passes the last held-out pick by §5.4's pooled rule, with that pick rescored on each fresh `check`.

At close, the last round's `check` rescores the top 3 per class at each cap. The shortlist is the best `L`, the best `N`, the best `R` and `default_replay` at each cap. `sealed` is scored once. `SEASON_k.md` holds results, lessons and the next plan. The user sets spending ceilings for each set of rounds (§16). Reaching one pauses the program at a round boundary with that report in hand, and with the reserve for the held-out read already set aside.

---

## 6. Data contract

"must capture all the experiment data so we can analyze deep." Every entry saves enough to diagnose it later without rerunning the method. Patches are all saved, so any deeper read costs one cheap replay job. Nothing is deleted: the bucket denies deleting versions.

| level | saved | form | size (assumed; measured by the round jobs) |
|---|---|---|---|
| every entry | patch, chain, parents, class, seeds, config, prompt hash, `env.json`, coherence measures | `entry.json`, `patch.*` | KB to GB by N |
| every generated item | item id, word rank, `in_fit` (1 if the item's word is among the data ids of a `fit` call in the entry's lineage, 0 if not, `null` if a `python` cell in the lineage calls `backward` outside `fit`), prompt bytes, parse boundaries, generated bytes, `stop`, per-byte probability and rank of gold, first-error position, gold, correct | `items.parquet` | about 1 KB per item |
| every `fold` item | item id, choice scores, chosen, gold, correct | `items_fold.parquet` | small |
| every LLM run | every turn: prompt, response, thinking when returned, tool call, code cell, output, forecast, reason, notes at each handoff, usage | `turns/`, `calls.jsonl` | about 100 MB per run |
| every LLM cell | cell, GPU-s, CPU and GPU utilization, kind, hypothesis id, outcome | `cells.parquet` | small |
| every editor helper call, v2.6 | function, a summary of its arguments (layers and neurons, no tensors), time | `tool_use.jsonl` | small |
| every `write_neuron` call, v2.6 | layer, neuron, slices, reason, time | `patch_reasons.jsonl` | small |
| every editor-written tool, v2.6 | the function, its docstring, the run and turn that wrote it, as harvested after the round (§9.7) | `rounds/Rk/tools/` | small |
| every gradient step group | loss per term, gradient norm per tensor, update norm, mask, data ids, LR, realized change | `fit.parquet` | MB |
| every entry, tensor level | per-tensor change, `carry`, rank sketch, on-support and off-support gradient norm | `tensors.parquet` | MB |
| every entry, layer level | per-layer ‖h_patch − h_S‖ on `probe`, gradient share by part | `layers.parquet` | KB |
| every entry, neuron level | on `probe`, per neuron per 13 groups (12 tasks plus ordinary text), mean and mean absolute activation, body neurons plus encoder and decoder layers | `neurons.npz` | about 14 MB at 1B, body only |
| any entry, on demand | next-byte distributions on `dev`, hidden states on 8 `probe` items at all layers, both parses on `probe`, by replay at about 0.01 GPU-h | `deep/` | about 160 MB |

Saved results are at `s3://pg-lineage-769063704696/results/bytegraft/<round>/<entry>/<attempt>/out/`. Each entry saves inside its loop, so a killed job keeps its data. `analysis/` holds a loader that joins all entries by id, so any two entries can be compared neuron by neuron.

Every readout holds three numbers or is CANCELLED and rerun: fit on both sides (S and F on the same items), a positive control that fired, and an identity value.

Estimated storage: about 2.2 GB per round, 22 GB for ten rounds, about $0.50 per month, before large patches (assumed; measured by the round jobs).

---

## 7. Round 0: instruments

These checks protect every lesson, so they are the one place we hold position until they pass. A check that has not passed means: fix the instrument, rerun, write what we learned. A fix may change code, environment or settings, and never items or lines. The named failing input must fail.

J0a runs G-BODY. J0b runs G-IDENT, G-CUTE, G-DECODE, G-GRAD and G-APPLY. J0c runs G-SEAL, whose bucket half is read once a candidate exists to score on the held-out set. G-DRY runs locally before J0a. The preliminary-measurement job `look2` runs the agreement check G-TWIN (v2.5).

**J0a `ids`, `--type r7i.xlarge`, about 0.25 instance-h** (measured: `results/smoke_ids_1/metrics.json`, `seconds`, 81 s of steps). S body against O, 176 tensors, both F32, plain hash. Per-tensor Δ = F − S: norm, cosine with −S, rank sketch, weight-decay fit c in Δ = −cS + rest, per-neuron ‖Δ(n)‖. Low 16 bits of F's values, to name its master dtype.

**J0b `env`, GPU, about 1 GPU-h** (measured: `results/smoke_env_1/metrics.json`, `seconds`, 992 s of steps on the smoke items). Enter the baked venv (`bytegraft_venv.ensure`). Load S, F, O. Measure `decode` and `forward` bytes per second on L40S, and training bytes per second through `fit`, with its padding and batch rule. These set `f`. Measure `decode` throughput with 1, 2 and 4 batch-1 processes. Run the O reads with and without BOS, and record the choice.

**J0c `sandbox`, GPU, about 0.5 GPU-h** (assumed; measured by J0c, whose run is at `results/bytegraft/smoke/sandbox/3`). Everything §9.1 relies on.

| check | rule | failing input |
|---|---|---|
| G-BODY | S's body equals O's, by hash. Label `BODY=O`, or `BODY=NEAR` with the tensor list. Under `BODY=NEAR`, W2's transfer adds a read of the difference | swap two layers: must not match |
| G-IDENT | logits on 64 fixed inputs equal bitwise across two processes. If only `decode` outputs match, stamp `FLOAT-DRIFT` and continue, and replay equality means at least 99.9% of `dev` items. `joint` after `decode` in one process equals `joint` in a fresh process. 50 items in two orders give equal outputs | one flipped value must fail |
| G-CUTE | `fold` through OLMES on the published 14,000 within 3 SE of F's 57.2 and of S's 26.2. O's 23.6 is reported. On a miss, run the OLMES command at batch 32. If that reproduces, the check passes and the batch gap is saved | gold shuffled on 3,000 published items must score under 10; Yes/No keeps about 8.3 |
| G-DECODE | on 300 items, `decode` returns L bytes or a recorded stop; `token_decode` the same; sample check passes | head patches forcing class 3 and class 1 score wrong with no raise; a program that echoes the prompt scores 0 |
| G-GRAD | At the last position before padding, gradients flow through the mLSTM to body and decoder masks. In `eval()` the last S mod 16 positions run a forward-only Triton step with no autograd, and `train()` asserts S % 64 == 0; here S is the sequence length. So every gradient read pads to a multiple of 64 in `train()`, through one helper, `grad_pass`. `fit`, `rank_delta`, `gains`, `scalar`, the gradient-Δ selector and the on-support and off-support reads use it. The mLSTM GPU kernel's help text says an unpadded `backward()` in `eval()` returns a partial gradient at the tail. 20 steps lower CE on a tiny set. Scores from `train()` and `eval()` GPU kernels agree within 2 paired SE on 300 items. At one answer byte, a finite difference on one mLSTM weight agrees with autograd within 10%. Realized changed entries equal the mask | a zero-size mask changes nothing; a tail position in `eval()` reads zero gradient through the mLSTM |
| G-APPLY | `apply` then replay in a fresh process gives equal hashes at 1 and 8 threads, and equal `dev` results | one changed value must fail |
| G-TWIN | the agreement check: `decode_tf` agrees with `decode` on at least 99.5% of `dev` items for S, F, two swap states and α = 0.5, both directions of disagreement counted, 5 disagreeing items saved with both outputs; speedup at least 3×. Else CANCELLED, and `decode` scores `dev`. The same job reads `decode` throughput with 1, 2 and 4 batch-1 processes. **Failed on 2026-11-07, so `decode_tf` is cancelled and `decode` scores everything:** agreement 0.457 to 0.864 and speedup 1.6 to 1.8 on 1,200 published items, with `decode_tf` correct on no item (measured: `look2` metrics, `G_TWIN.verdict.same.agreement_min`, `G_TWIN.verdict.same.speedup_min`, `twin_F.same.C_tf.C`). The cause was a parse bug, fixed in commit `948262231` (`instruments_2026-11-08.md`); the fixed scorer has not been rerun. `decode` took 0.22 s per item on one process (measured: `look2` metrics, `twin_S.s_per_item_decode`) and gave 8.69 items per second with four processes (measured: `look2` metrics, `throughput.4.items_per_s_total`) | a teacher-forced scorer that reads the gold byte's own logit, not the argmax, must disagree on items where `decode` stops early; one flipped answer byte must read incorrect on both |
| G-SEAL | J0c: default role refused on the held-out bucket; scorer role reads it; kernel network probe refused; patch symlink refused; scorer buffer pattern not found by the kernel after free, with a same-process control that shows the scan works; kernel paused (cgroup freezer) while the scorer runs | each probe has its expected answer |
| G-DRY | `bytegraft_dryrun` passes all pure logic on tiny tensors with samples written, prints `BYTEGRAFT_DRYRUN_OK`, and 8 draws from one method give rank-test p above 0.05 in at least 95% of simulated seeds | an injected fault in the rules must fail it |

---

## 8. First five rounds

`RESEARCH_methods.md` "First five rounds" is adopted, including every outcome table, with these changes. Where they differ, this file wins.

| round | focus | GPU-h × f (assumed; measured by each round's jobs; §16 holds the v2.6 L40S figures) | LLM runs | what changes from that text |
|---|---|---|---|---|
| first row of every round, 1 to 5 | the research pass (`MISSION.md` item 9, §5.1) | 0 | one Claude Code subagent on Opus, no GPU | new, v2.6. Output `research_pass_<date>.md`, and the rows it adds to `LIT_surgery.md` §9, each with what we adopt and the test here that would show the adoption helped. Pass 1 is `research_pass_2026-11-08.md`, merged 2026-11-08 |
| 0 | instruments | 2 | 0 | new, §7 |
| preliminary | L1 to L8, the agreement check, the known-answer run R1 | 2 | 1 | new, below. Its numbers may rewrite round 1 before pre-registration 1 |
| 1 | measure and map | 10 | 0 editors; 2 readers and 2 reader control runs, through the API | two stages below; adds forced parse, F′, `row`, `decode` on published words, the layer map, accuracy with one slice kept, F's body into O. v2.6 adds stage A's opening reads and stage B's comparison set (adoptions A1 to A7, A13, A16 to A18; openings O1, O2, O4, O5). Reader runs R-A after stage A and R-B after stage B |
| 2 | coherence head-to-head | 7 | 0 | each fit goes through `fit` under one accounting step. Runs on its own instance while round 3 runs |
| 3 | first editors | 20 | 5 editors, 1 reader | a fixed block, below. Starts from the first P0, after stage B and the tag `bytegraft-nonllm-1`, without waiting for round 2. Two of the four P0 runs have identical goal text, P0 and allotment (adoption A9). Adoptions L2, L5, L6, L7. Ends with reader run R-3 and the interim W0 read (§10) |
| 4 | combine and shrink | 14 | 3 editors, 1 reader | 3 chained editors; `N` recipes fixed earlier run here. Adoptions L2, L4. Reader run R-4 |
| 5 | long shots, hold-outs, the held-out read | 15 | 3 | v2.6: the three runs are adoption L3's pair and adoption L1 (below), ending just before the shortlist; adoption L2; 3 GPU-h × f of it is the reserve for the held-out read |

2026-11-09, the owner's decision (`JOURNAL.md` 2026-11-09): R1 runs after the rehearsal's stage B, before round 1; round 2 is cut to about half, the freed GPU-hours kept for following up findings; round 3 waits for the editor's attention tools; no new C or Y label is added here until the first editor run has ended.

**Text in and text out goes to the API** (`MISSION.md` item 8). Reader runs, their control runs, and the neuron job lines inside them run through the API, with no GPU and no Claude Code subagent; each run's dollars are recorded per run in `infra/operations/credits/ANTHROPIC_KEYS.md` and in its usage rows (§9.4). API dollars are the scarce resource, so every such run is listed in §16 before it runs. Work that needs execution (code, dry runs, launches, watching jobs, journaling) goes to Claude Code subagents on Opus, at most two at once.

**The known-answer rule** (`MISSION.md` item 5). A new instrument first shows its output on an item where the right answer is known, beside that answer. Until that check exists in a dry run, its numbers enter no table: not the results table, not `stage_a.json`, not a reader's input. The eight instruments that had none in `instruments_2026-11-08.md` §6 (layer map, `slice_support`, `graft_body` for the O reads, the neuron map, the R1 defect, `with_override`, `dense_fit`, `compose_layers`) got one in commit `f40a466e5`, with the seven per-item instruments of §2.0, `realized_change` and `sparse_sample`; the v2.6 reads below got theirs in `b217c9cd3`. `instruments_2026-11-08.md` §9.2 lists every check with its known answer. On the real model, two checks come on top: the deciding-row check, under every per-item instrument (stage A, below), and the check on `attribution` (§3.8).

**Unexpected observations get their job in the same round.** Any observation that no hypothesis predicted is written into the round's `PLAN.md` the moment it is seen, with the cheapest test that would tell what it is. When that test fits in one job and the planned next step can wait, the job runs in the same round, before the planned next step. It is journalled in `JOURNAL.md` as an exploratory deviation, and its lesson line enters `lessons.jsonl` like any other.

Conflicts settled here: word pool numbers come from §3.4; "at 3 sizes" becomes the two caps; "2 scripted continuations" becomes the block below; per-task floors are §10's T rule; halving in `RESEARCH_methods.md` D starts at 400 `dev` items, stratified by task, not 133; "size cap halved" becomes round 5's S50/10; "at most 5 patches" becomes §5.5's shortlist; rule 3 of `RESEARCH_methods.md` D gives way to §5.4's pooled rule; "tighten floors" in round 1's scalar row becomes: that reference's gain prints beside every entry; the share columns of that table give way to §8's blocks.

**Preliminary measurements, before pre-registration 1.** Spend the first GPU hour on them. These reads use published words and training-list words only, kept out of `dev`, `check` and `sealed`, so nothing pre-registered is at risk. All are exploratory and quote no result.

| read | what | what it could change |
|---|---|---|
| L1 | 20 printed outputs per task, S, F, O, `decode` and `ffold`, with the per-task table on published words | where the points are, and how S falls short |
| L2 | token split: single-token against multi-token training words, matched on length and rank band, 300 a side, 3 tasks, S and F | whether fresh words measure the same skill |
| L3 | rank cutoff: dictionary words just inside and just outside Bolmo's training list, 3 tasks. F is the read, S the control | whether seeing a word in training matters |
| L4 | dense F′ curve at 0.1M, 1M, 5M and 17M tokens, scored zero-shot and 4-shot, plus one fit arm on 4-shot prompts | how cheap the skill is, and whether the training format matters |
| L5 | the same fit at 5M, restricted to body, to decoder plus head, to encoder | where the skill can be learned, which decides how W2 transfers the patch |
| L6 | one masked fit on top-gradient support at 10⁴, 10⁵, 10⁶ and 10⁷ | S50 before anything is pre-registered |
| L7 | the agreement check on S, F, two swap states and α = 0.5, and `decode` with 1, 2 and 4 processes | whether `dev` reads can be 3 to 5 times cheaper (measured: no; speedup 1.6 to 1.8 by the teacher-forced scorer, which is cancelled, and 8.69 against 4.48 items per second for `decode` with four processes against one: `look2` metrics, `G_TWIN.verdict.same.speedup_min`, `throughput.4.items_per_s_total`, `throughput.1.items_per_s_total`) |
| L8 | F's body into O at α = 1 and 0.5, `token_decode` on training-list words | whether W2 is live from the start |
| R1 | the known-answer run: F_def is F with the down-projection columns of its 100 top-‖Δ(n)‖ neurons in layers 12 to 15 set to zero, raised to 300 neurons if the drop is under 5 points. The drop is 3.58 points at 100 neurons and 5.42 at 300, by `decode`, so F_def uses 300 (measured: `look2` metrics, `R1_defect.100.drop`, `R1_defect.300.drop`, `R1_defect.chosen`). The editor gets F_def as recipient, F as donor, the planted size as cap, the real tools, `t_dev` and `t_fit`, and one allotment. Pass: a commit within 2 points of C(F) at or under the planted N. Fail: fix prompt or tools, new goal hash, rerun; the lesson is saved before any real run. v2.6: R1 also records the precision and recall of the neurons named in the editor's reasons (`patch_reasons.jsonl`) against the planted set (`out/planted.json`) (adoption A11). v2.7 (review C1): that score reads the reason rows of the standing commit's support only, since writes later undone by `reset()`, `load_patch()` or another commit stay in the file; the score over every row of the file is kept beside it under its own label. Its defect's comparison is adoption A6's random arm, matched on realized change (§3.8) | what the editor instrument outputs when the answer is known; first live call, turn time, refusal behavior; the one place we have ground truth for "a reason for every neuron" |

**Round 1, stage A, reads and adoption A4's two fits.** v2.7: stage A runs in the order the code runs it (`stage_a` in `infra/aws_pg/jobs/bytegraft_round1.py` at `b217c9cd3`): the references `R1.S`, the empty patch `R1.empty`, `R1.F` and `R1.F2` on `dev` and `check`; S and F read again on the 1,200 published items; the deciding-row check (after S's reads on `dev` and on the 1,200, whose first errors give the deciding offsets, C51); the keystone list (stage A review C5); A1; then the reads that decide nothing: the look2 comparison and the ieee diagnostic (C53), the forced first divergence read (O10, Y37), the parse swap (O13, Y38), the first-divergence table and the unchanged-entry counts of Δ (C52); then the opening reads below, from A17 to openings O1 and O2. Each opening read's record is written to `stage_a.json` and synced as it lands, so the empty patch, the bases, the check's outcome and A1 are on S3 before any read that decides nothing runs, and none of those can lose them (C54; review of 2026-11-09, N6). A `_decide` that does not settle still raises wherever it runs: on deterministic kernels it cannot happen, so it is a fault, not data; then items 1 to 12, with A16 after the layer map (item 9), which it reads, and the keystone counts after the neuron map (item 12). The job opens with `dev` and `check` reads, so it waits for pre-registration 1 and the item-set build. Each read is a record with its item rows (`rounds/R1/stage_a_<read>.json`, and `stage_a.json` under `v26`), not a results-table entry; the empty patch is the one exception. Each carries its cost and the prediction of §15 it reads. Reads whose prediction compares with a number of the preliminary measurements run on the 1,200 published items, where that number was measured; the others run on `dev`. A `dev`-sized read is 1,200 items, about 138 s with four scorer processes (measured: 8.69 items per second, `look2` metrics, `throughput.4.items_per_s_total`). Every number below waits for its instrument's known-answer check (the known-answer rule above).

- **The empty patch, the first entry after S (review U6).** The empty patch, committed once as `R1.empty`: S read a second time by `decode` on `dev` and `check`. Its `break_dev` is the floor for every break rate: a break rate at or below it is not a change. Expected 0.0; under `FLOAT-DRIFT` (G-IDENT), no more than the flip count. Record: `stage_a.json` `v26.empty_patch_floor`, with `break_check` beside it. Cost: one entry, 0.16 GPU-h for `dev` and `check` and about 0.13 for its guards (§16).
- **The deciding-row check, before A1 (review U1; C51).** Every per-item instrument of §2.0 rests on `_decide` reproducing the row of `generate` that predicts the deciding gold byte j*, S's first wrong answer byte under `decode`, or the first gold byte that is not a space when S gets the item right (§3.8, C51), and no fake can show a difference: the fakes' `generate` recomputes every row, while Bolmo's runs cached step kernels. On the 1,200 published items, for S and for F: `_decide`'s input (the prompt plus gold[:j*]) against this job's own `bases` rows (S and F on the 1,200, written by `generate` in this job's environment, the rows j* comes from; review of 2026-11-09, C1) at answer position j*: its boundaries from C-1 on against `boundaries`, the byte it picks (the folded argmax over 520 classes) against the id `decode` generated at j*, and the deciding byte's folded probability against `gold_prob[j*]`, judged by C53's rule with C56's (bytes and log p compared only on reads whose bits all agree; a read whose bits disagree only at or below the 0.1-logit line is counted as "parse differs at a tied bit"; outcomes "equal", "equal within float rounding", or a stop), with the per-item records in `rounds/R1/stage_a/deciding_rows.jsonl`. The invariant: on items read by S's first wrong byte, S's pick at j* is not the gold byte; a violation above the 0.1-logit margin line stops the job (a j* one byte early compares a byte S writes right, which the byte comparison passes and this does not). An S item with no stored position also stops the job (C54): j* comes from S's own rows, so S always wrote gold[:j*], and a j* one byte late would move every S-wrong item there. After A1 (C54), two records that never stop the job: the look2 comparison, look2's stored rows (`twin_S_decode.parquet`, `twin_F_decode.parquet` at `results/bytegraft/look2/1/twin/out/`) against this job's, per model the items whose first error or byte at j* differs between the two jobs and the items look2's rows lack (`missing_in_look2`, counted, not raised); and C53's diagnostic under `TRITON_F32_DEFAULT=ieee` on 5 items per task drawn by seed 20261109, in a child that loads S alone with its tokenizer from S, the free GPU and host memory recorded before the child, and one `tl.dot` against float64 in each environment. Records: `stage_a.json` `v26.look2_comparison`, `v26.ieee_diagnostic`. For S on an item it got wrong, the stored byte is S's wrong byte and the stored gold probability is far from 1 (median 0.164 on the 350 items F gets right and S wrong), so the tolerance has teeth. The stored rows hold a step for that input only where `decode` itself wrote gold[:j*]; other items are counted in `no_stored_position` and not compared (look2's F wrote gold[:j*] on 350 of those 350, measured offline on 2026-11-09). A stop writes the ids (with S's items that had no stored position) to `rounds/R1/deciding_row_mismatch.json`, adds the record to `stage_a.json` beside what it already holds, and stops the job before A1; on a fake core whose `generate` answers from a table, not its forward, the outcome is recorded and the job goes on. The record also counts `parse_differs_S_F`, the items whose deciding parses differ between S and F, and per model `deciding_offsets` and `deciding_rules`. On every item whose input holds the gold's leading space (a spaced gold with j* at least 1) it also records whether the predictor's own bit at the last prompt byte C-1, with the space ahead, equals the forced step's class there, the one `_decide` keeps (Y36; one predictor forward per such item): `predictor_bit_at_C1.{S,F}.{read, same, differs}`, up to 20 differing ids in `predictor_bit_at_C1.{S,F}.differs_ids`, and Y36's text in `predictor_bit_at_C1.prediction`. Record: `stage_a.json` `v26.deciding_row_check`. Cost: the parse settles in at most j* + 2 forwards, typically two or three, on inputs of the prompt plus j* bytes (j* median 4, 90th percentile 19 on the 350), about 2.5 forwards per item and model, about 6,000 in all, about 0.17 GPU-h at the rate the C49 text assumed (5,000 forwards, 0.15 GPU-h); assumed, measured by stage A.
- **The forced first divergence read, after A1 (opening O10; adoptions B2, B3; C52; C54; Y37).** First, one forced decode with `generate`'s processor-list builder watched: the list must be exactly [`ForceGold`, `StepLog`], or the read stops, since a processor `generate` added by itself would change what is forced; the class names go in the record (`generate_processors`). On the items of the ten generation tasks among the 1,200 published items that S gets wrong (this job's S rows), on S: `generate` with a logits processor that keeps only the gold byte's two classes for answer bytes 0 to j* (j1 = j*), then free to the usual stop; if still wrong, its first wrong byte j2 > j1 forced the same way (bytes 0 to j2), and once more for j3. In the same read, one teacher-forced pass over the whole gold on the forced-prefix parse: per answer position the byte `generate`'s rule picks (the argmax over 520 classes, folded), the gold byte's rank and probability and its margin over the best other byte; `sdt`, the count of positions whose picked byte is not gold (Deiseroth's divergent tokens). Kept whole per item under `rounds/R1/stage_a/forced/` (`items.json`, one record step per task, and `items_forced.parquet`), which no pattern of the editor's data folder reaches and no reader reads; `rounds/R1/stage_a_forced.json` holds the summary and the per-task counts only (review of 2026-11-09, U3). The counts over every S-wrong item, over those F gets right, and over Y37's population as amended (C54): those F gets right whose first wrong byte is not the last gold byte; Y37's outcome on that population; beside it, the share over every F-right S-wrong item with the items completed by construction counted, and per item whether the first and the last forced byte was the last gold byte. Per item (review of 2026-11-09, N1, N7): whether `sdt`'s first counted position is j*, the top-two margin of the teacher-forced row where the two first part, and the passes of the `sdt` parse; the record counts the items where they differ with that margin above 0.1. In the same read (review of 2026-11-09, U2), each forced run that is still wrong is compared at its first wrong byte with `_decide` there under C53's rule: the cached run's parse over a prefix holding forced bytes, where the model's own choice was not gold; and F, forced through j* − 1, on 5 items per task, drawn by seed 20261109, among those where F's own row did not write gold[:j*]. Recorded as `v26.O10_forced_first_divergence.forced_parse_check`, with its quantiles in the lesson line; it does not stop the job. It was recorded only at its first meeting with the model; C56 is its first rule: bytes and log p compared only on reads whose bits all agree, and a read whose bits disagree only at a tie counted as "parse differs at a tied bit" with its id. Record: `stage_a.json` `v26.O10_forced_first_divergence`, with Y37's text as `prediction`. Cost: about 830 items × 4 passes, about 0.2 GPU-h in one process (assumed; measured by stage A).
- **The parse swap, after O10 (opening O13; C55; Y38).** On the published items of the ten generation tasks that F gets right and S gets wrong (this job's S and F rows; 350 in look2's rows), at C51's deciding offset j*: S's and F's forced-prefix parses of the prompt plus gold[:j*] (`_decide`), then S's plain forward under F's mask and F's under S's, read at the deciding row: the pick, whether it is the gold byte, the gold byte's folded probability and B4's three margins, beside each model's own values (`lib._parse_swap`). Per item, whether the two masks differ and where: the prompt's predictor bits, C-1, and offsets inside gold[:j*]. The per-item records go to `rounds/R1/stage_a/parse_swap/` (no pattern of the editor's data folder, no reader input). A third forward per model (review U1): its own prompt bits with the other model's bits from C-1 on, on which Y38 is read. The record counts, per task and over all, among items whose masks differ, the picks that become the gold byte for S under F's parse and stay the gold byte for F under S's, and the mean margin change each way; Y38 reads those two shares. On items whose masks are equal both swapped reads are the same forward as the model's own, so a nonzero difference there stops the job with the ids. Record: `stage_a.json` `v26.O13_parse_swap`, with Y38's text as `prediction`. Cost: two forwards per item, about 700, under a minute (assumed; measured by stage A).
- **The first-divergence table (openings O9, O12; adoptions B1, B4, B6; C52).** `rounds/R1/first_errors.jsonl`: one row per item of the ten generation tasks on `dev` and on the 1,200 published items (never `check`), the row of `infra/pg/bytegraft_first_errors.row` (the logic of `results/look2_first_errors/first_errors.py`, one copy) from this job's S and F rows, with `set`, S's three margins at j*, the class of the deciding gold byte and of S's byte (letter, space, quote, stop, digit, other punctuation), on the eight editing tasks the first edit row and the kind of S's first error relative to it (C58, opening O15), and on the published items the forced-byte count and `sdt`. Record: the kinds counted per task for `dev` and the published items (`v26.first_errors.sets.<set>.kinds`). It is in the editor's data folder (§9.2), less the rows that hold a drawn `check` word or sentence, counted in the folder's `mount.json` (C54; the table under the results-table root keeps every row), and in the reader's requests (up to 40 S-wrong `dev` rows per task). Record: `stage_a.json` `v26.first_errors` (counts per set and task; B6's share of S-wrong rows whose deciding byte is not a letter, above 10% the rule is revisited).
- **The unchanged-entry counts of Δ (adoption B7; C52).** Per tensor of Δ = F − S, the count of entries with |Δ| ≤ 1e-5 and the count bit-equal, with totals over the body MLP tensors and over all. No forward. Record: `stage_a.json` `v26.delta_unchanged`.
- **S and F on the 1,200, in the same job** (`bases`). Every comparison on the published items in stage A is then a pair read in one job; A1 compares with this S. Cost: 2,400 `decode` items, 0.08 GPU-h.
- **The keystone list, before A1 (stage A review C5).** Adoption A13's keystone neurons are read here, from S's activations on one `dev` prompt per family (six forwards), so that every random comparison set of stage A (A17, A4, A6) is drawn again with the next seed while it holds a keystone neuron, at most 10 draws; past that the last draw stands, recorded with the count it holds. Record: `stage_a.json` `v26.keystones_before_random_sets`, and `keystone_draw` in each random set's record.
- **Adoption A1, the one-ulp read, the first opening read.** S with one float32 ulp added to every entry of `model.norm`, scored by `decode` on the 1,200 published items (against S read in the same job, above; look2's saved rows are read only by the deciding-row check), on `dev` and on `check`: C, and the count of items whose output changes (Y26). XLRA saw one rounding step in an untouched tensor move a suite by about 5 points; our "within 2 points" and "drop of 5" rules sit near that. If Y26 is refuted, those rules are rewritten before any other data is seen. Cost: 4 `dev`-sized reads (1,200 + 1,200 + 2,400 items).
- **Adoption A17, the DARE sample.** S plus a uniformly random 0.1% and 1% of the entries of Δ in the body's MLP tensors (805,306,368 entries: 16 layers × 3 matrices × 2,048 × 8,192), each scaled by 1/q (1,000 and 100), on the 1,200 published items (Y33). Beside each: the most-changed neurons by ‖Δ(n)‖ holding the same count of stored numbers (131 and 1,311 neurons, F's values copied), and random neurons of the same count, max(1, round(q × 805,306,368 / 6,144)) whole neurons, first scaled to the top set's weight-change energy as the source study matched them (`rnd_e` of `infra/pg/n13_arms.py`, branch `clean-neurons`), then dosed to the top set's realized change by §3.8, with both scores kept. Known answer on a fake: fraction 1.0 equals S with F's MLP tensors, by hash (it equals F only where F − S lies in the MLP tensors alone). On OLMo-3.1-7B-RL-Zero-Math a random 0.1% of the MLP change scaled by 1,000 read 85.2 on MATH-500, against 92.0 for the full model, 57.2 for the base, and 57.6 to 63.8 for its most-changed 0.1 to 3% of neurons (`studies/next/20_ABSTRACT.md`). If Bolmo's Δ can be sampled the same way, the first question becomes the structure of Δ, not the choice of neurons; if it cannot, the skill is more localized than that RL gain and the circuit picture has room. The weight average at α 0.5 reads 31.5, below the linear midpoint of 39 (measured: `look2` metrics, `twin_alpha_0.5.C_decode.C`, as read in opening O6), so the response to Δ is not linear here. Cost: 8 `dev`-sized reads (2 samples, 2 most-changed sets, 2 random sets each read unscaled and dosed).
- **Adoption A18, the check on `attribution`.** The check defined in §3.8 (C50, Y34), at the deciding row of C51 (S's first wrong byte on each item; the copy-effect set's items are all S-wrong), on the copy-effect set's first items, up to three, written to the record before `attribution` is used anywhere: `stage_a.json` `v26.A18_attribution` and `rounds/R1/stage_a_attribution.json`, the per-neuron lists in `rounds/R1/stage_a/attribution/`, and `attribution.json` for the editor's data folder. Then (O14, C57, Y39) the same check at body layers 0, 5 and 10 on the item that decided the last layer, default environment only, one record per layer under `layers`; `attribution` is offered only at or above the lowest checked layer from which every checked layer passed (`offered_from_layer` in `attribution.json`), and the copy-effect map's second list reads it only there. With a spread of 0.0 between two identical forwards the 200-neuron condition cannot fail; it stays. Every A18 read, at each layer and target and in both row variants (adoption B9), also records the exact ablations needed in attribution order to recover the exact top 10 and top 20 neurons by |change|, and the least-squares slope of the exact change on the attribution; recorded only, the offer rule stays the Spearman. The every-row read (adoption B10) ablates its top 20 neurons by exact every-row change twice more, at rows 1 onward and at row 0 alone (40 forwards per layer), with their cancellation ratios and row-0 shares. Cost: 8,192 forwards per item and environment at batch 1, two to four reads (one to three items in the default environment and the last again under `ieee`), about 0.15 to 0.3 GPU-h (assumed: about 33 ms a forward; measured by stage A). §16 still prices it at 0.01.
- **Adoption A2, the copy-effect map.** For each of 300 candidate neurons, `copy_effect(layer, [n], items)` on the copy-effect set: items gained and lost. Candidates: the 150 top neurons by ‖Δ(n)‖, and the 150 that appear most often in the per-(item, layer) top 20 of `attribution(F, item, layer)` over the copy-effect set and the 16 layers, ties broken by summed \|attribution\|; if adoption A18's check does not offer `attribution` (a Spearman below 0.7, or not decidable at this size), the top 150 by task contrast take their place, ranked by `neuronmap.contrast_neurons` on S's `probe` items, the neuron map's own contrast ranking, computed here because the map is built later in the job. A neuron on both lists is replaced by the next of the second list. `copy_effect` reads S's rows once per item and caches them, and writes F's three slices into S's model and restores them, so S's state hash is unchanged. The map is a ranking, not a matched comparison: its 300 copies carry no realized change. It goes into the editor's data folder (`board/neurons_topk/copy_effect.json`) beside the norm-ranked list, which is labelled a comparison (Y30); `neurons.json` becomes {`chosen`, `comparison_by_delta_norm`, `uniform_comparison`}, the last holding item 12's 50 uniform neurons, and the neuron map reads contexts for the union of the three lists. Cost: 300 × 50 = 15,000 item scorings plus S's 50 rows, 15,050 `decode` items, 0.48 GPU-h with four scorer processes, plus about 0.02 for the 800 backward passes of the candidate screen (assumed; measured by stage A).
- **Adoption A3, the position-dependent graft.** S running F's body weights only at body positions inside the answer span, against only at body positions inside the test item's instruction text, on the 1,200 published items. The answer span is the body rows from the last prompt byte C-1 on, which holds the deciding row (C51, at prompt coordinate C-1+j*); a row's position is the last byte of its patch; the instruction span is the last context line before ` Answer: "` (`items.instruction_span`). At the chosen rows every body module with weights outputs F's module, which is exact with the KV cache (running F's whole layers would write F's keys into S's cache). Read beside the body swap's gain of 18.5 points (measured: `look2` metrics, `twin_swap_body.C_decode.C` 42.3 less `twin_S.C_decode.C` 23.83) (Y28). Says where in the sequence the skill acts (Nief et al. 2506.20746). Before the two reads, a check on 72 items, 6 per task: grafting every row equals the body swap, grafting no row equals S, and `patch` with every neuron of the last layer from S into the working S equals S, each by output bytes and every gold probability within 1e-5; and the cached steps' row positions (stage A review C3): the answer-span graft's `decode` probability of the deciding gold byte against the plain forward's under the same hooks, judged by C53's rule on the probabilities, on the items whose `decode` wrote gold[:j*]. A share below 1.0 of the three graft checks, or a row-position outcome outside C53's two passing outcomes, stops the job before the two reads. No fake runs Bolmo's cached `generate`, so this is the first read of the row rule that `patch` and `step` also use (review U4); on the fakes, a span holding one known position grafts that row alone and positions one byte late fail, and the arms fake, which answers from a table, records the shares without the stop. Cost: 2 `dev`-sized reads and the 72-item check (about 430 `decode` items and 72 `patch` reads).
- **Opening O17, the body swap split into attention and MLP, after A3 (C62; Y42).** S with F's body attention tensors only, and S with F's body MLP tensors only, each norm with the sublayer whose output it normalises; each by `decode` on the 1,200 published items as A17's reads are made, with the per-task table, the gain against S's bases rows and the realized change on the probe items; the record names every tensor in each set, the entry counts, and any body tensor in neither. A third read, S with F's whole body in the same job (fifth review, U1), gives each half's gain as a fraction of this job's whole-body gain; Y42's registered lines still decide. A failed partial swap does not say an MLP-only patch written for S cannot work. Cost: 3 reads of the 1,200 items (3,600 `decode` items).
- **Adoption A4, the per-neuron scaling fit.** One learned multiplier per down-projection column on the 300 top neurons by ‖Δ(n)‖ of S (300 learned numbers; as a patch N = 300·H = 614,400 under §3.2), both signs allowed, fit with `fit`'s defaults (`B.DEFAULTS`, no `dev` reads during the fit; the multiplier step is lr / rms of the chosen columns, so one step moves an entry as far as `fit` would); against the same fit on 300 random neurons, matched by §3.8. G on `dev` (Y27). If 300 numbers move G, the smallest patch is tiny (Bushnaq, Goodfire). Cost: 2 fits and 3 `dev` reads (top; random, unscaled and dosed).
- **Adoption A5, the direction read.** S with the mean F − S residual difference at body layer 8 (body rows 1 to 5, after the BOS row, of the first 128 bytes of 10,000 D_o documents, F run under S's boundary mask, `own_masks_differ` recorded; row 0 is the BOS patch of every document, one fixed input, so it is left out and its mean F − S norm is recorded beside the rows used, stage A review C6) added at every position, against a random direction of the same norm, read unscaled and dosed by §3.8, on `dev` (Y31). If the skill is partly a direction, a patch that writes that direction from one neuron is a candidate (Minder et al. 2510.13900). Cost: 3 `dev` reads, plus forward passes of S and F over the 10,000 prefixes, about 0.3 GPU-h (assumed).
- **Adoption A6, the gate-row ablation.** F with the gate-projection rows of R1's 300 neurons zeroed; and F with the down-projection columns of 300 random neurons of layers 12 to 15 zeroed, matched by §3.8 to R1's defect, as the comparison for R1's drop of 5.42 points (measured: `look2` metrics, `R1_defect.300.drop`). On the 1,200 published items, with F_def read again in the same job (Y29). The planted list comes from `--planted` (look2's `metrics.json`, `R1_defect.300.neurons`); without it, the job recomputes look2's rule, at most half the neurons of layers 12 to 15. Sun et al. and Ruscio and Thompson find the change in the input rows more than the output columns; this also says what R1's known answer is made of (opening O3). Cost: 4 `dev`-sized reads (gate rows; F_def; random down columns, unscaled and dosed).
- **Adoption A13, the keystone count.** S with its keystone neurons' down columns zeroed (the top 300 by mean \|activation\| on one prompt per task family, intersected over six families: `contains_word`, `spell` for the character side, since no word-level spell task exists, `ins_word`, `del_word`, `sub_word`, `swap_word`), C on `dev` and the loss on D_o in `joint` bits over 64 documents of 512 bytes, against random neurons of the same count read unscaled and dosed by §3.8; then the count of keystone neurons inside every random comparison set and every support, written beside each. A random set that holds a keystone neuron is not a fair comparison, so the keystones are read before A17 (above) and every random comparison set is drawn again while it holds one. Cost: 3 `dev` reads and counting.
- **Adoption A16, the layer-correlation line.** The Spearman across the 16 body layers between ‖Δ‖/‖S‖ per layer and the layer map's single-layer G. Says whether weight change predicts function in this pair (opening O2). Cost: free once the layer map exists.
- **Openings O1 and O2, swap-map and layer-map entries.** S with F's body and F's decoder together, on the 1,200 published items, beside the body alone at 42.3 and the decoder alone at 13.6 (Y32; measured: `look2` metrics, `twin_swap_body.C_decode.C`, `twin_swap_decoder.C_decode.C`, as read in opening O1). S with F's layers {0, 15}; with layers {0, 15} and F's decoder; with layers 0 to 3, against the layer map's last-4 entry (layers 12 to 15, H1's region), on `dev`. Of the 300 most-changed neurons, 65 sit in layer 0 and 22 in layer 15 (measured: `look2` metrics, `delta_by_layer.top300_count_by_layer`, as read in opening O2). Cost: 4 `dev`-sized reads.
- **Opening O5, the `contains_char` items, before round 1.** Five `contains_char` items from the saved `twin_F_decode.parquet`, each with prompt, gold and output, and the gold balance of the task; no GPU. The task reads 48 to 55 raw on every state, F included, 0.0 to 1.9 after the chance correction (measured: `look2` metrics, `twin_<state>.C_decode.tasks`, as read in opening O5). If the items or the prompt are broken, a fix of the items or the removal of the task from the mean is recorded in `JOURNAL.md` and in this file before any round-1 data is seen.
- **Opening O4, G per task beside every mean** (§3.3), in `stage_a.json`, `BOARD.md`, `BOARD_editor.md` and every reader input.

1. Published number. `fold` and `decode` on published words for S and F on the same 12 tasks.
2. Fresh gap by `decode` on `check`, F twice.
3. 5-part swap, single and leave-one-out: body, decoder, encoder, head plus norm, predictor, with a swap of an empty part equal to S by hash. Opening O1's entry, body and decoder together, is read above.
4. α line, 0.1 steps, body only and all parts.
5. `scalar`, `row`, gains-only.
6. **Forced per-byte parse:** `ffold` and `joint` on S with a boundary forced after each byte inside quoted words and the answer, on `dev` and published, about 0.01 GPU-h (assumed; the rehearsal measured 4,740 s for 48,384 items: `results/bytegraft/smoke/rehearsal_1/`).
7. Accuracy against Δ kept: copy the top part of Δ into S at every patch size, with selectors top ‖Δ(n)‖ (accuracy against neurons kept), top singular components, gradient-Δ dot (in fp32, §3.8), random mask (matched by §3.8).
8. Disagreement table. L40S rates.
9. **Layer map:** body layers from F into S, single layer and last k, 32 states, on `dev` by `decode` (H2). Opening O2's three entries are read above, so the map holds 35 states.
10. **Accuracy with one slice kept:** at S50 and S50/10, from item 7's top-‖Δ(n)‖ neurons, gate-projection rows only, up-projection rows only, down-projection columns only (H3).
11. **F's body into O** at α = 1 and 0.5, `token_decode` on `dev` (W2's ceiling, §11.1).
12. **Neuron map:** the top 300 neurons by ‖Δ(n)‖ and the top 100 by task contrast, 20 strongest contexts per sign on S and on F over D_c and D_o, 128 bytes before and 16 after, by the running top-K of `neurons_harvest.py`, written to the editor's data folder (§9.2). The neurons added to the map by the copy-effect map (adoption A2) get the same contexts, and so do 50 neurons drawn uniformly from all 131,072 body neurons by a fixed seed, the comparison for H4's job lines (adoption A12). The ranking by ‖Δ(n)‖ is labelled in the folder as a comparison, not a candidate list.

**Stage A as the code runs it, v2.7** (`infra/aws_pg/jobs/bytegraft_round1.py` and `infra/pg/bytegraft_lib.py` at `b217c9cd3`; rows 1, 4, 6, 8, 10 and 13 to 19 brought to the code after the stage A review's fixes, C49 and C50; rows 1 and 6 to C51 on 2026-11-09). One row for each place where the code differed from the v2.6 text. "Text" means the text above now says what the code does; "to resolve" means the code must change before the stage A launch, or the text must, for the reason given. None of this has run on a GPU.

| # | the code at `b217c9cd3` | status |
|---|---|---|
| 1 | Order: references and `R1.empty`, S and F on the 1,200, the deciding-row check at the deciding row (C51; S's rows on `dev` and the 1,200 give the library S's first errors), the keystone list, A1, then the look2 comparison, the ieee diagnostic, the forced first divergence read, the parse swap (C55), the first-divergence table and the unchanged-entry counts (C52, C54), each record written and synced as it lands; A16 after the layer map, which it reads | text (C42; stage A review C5; C51; C54) |
| 2 | A1 on the published items compares S with one ulp against S read in the same job; look2's saved rows are read only by the deciding-row check; S is float32, so the bf16 path is unused | text: a pair from one job leaves no drift between jobs in the comparison |
| 3 | A17's comparison sets: max(1, round(q × 805,306,368 / 6,144)) whole neurons; the random set scaled to the top set's weight-change energy (`rnd_e`), then dosed to its realized change | text |
| 4 | A18: every neuron of the last body layer ablated on F; Spearman(`attribution`, −`logit_change`) over the neurons above the two-forward spread, 200 to decide, up to three copy-effect items of the ten generation tasks; child processes in the default environment and `TRITON_F32_DEFAULT=ieee` | text (§3.8, C50) |
| 5 | A2: second list by count in the per-(item, layer) top 20, ties by summed \|attribution\|; the fallback by `contrast_neurons` on S's `probe` items; `neurons.json` holds three lists, with item 12's 50 uniform neurons | text |
| 6 | A3: answer span from the last prompt byte on (it holds the deciding row, C51, at prompt coordinate C-1+j*), a row at the last byte of its patch, instruction span the last context line before ` Answer: "`; F's module outputs at the chosen rows; the 72-item check with the row positions stops the job below 1.0 | text (stage A review C3) |
| 7 | A4: `fit`'s defaults with no `dev` reads; multiplier step lr / rms(chosen columns); k = min(300, neurons/2), which binds only on a fake | text |
| 8 | A5: F under S's boundary mask on the first 128 bytes of each document; rows 1 to 5, the BOS row left out with its norm recorded; `own_masks_differ` recorded | text (stage A review C6) |
| 9 | A6: F and F_def read again in the same job; without `--planted`, the planted list is recomputed by look2's rule | text; the launch passes `--planted` (row 18) |
| 10 | A13: down columns zeroed; K = min(300, neurons/10) per family; `spell` for the character side; random set dosed; D_o loss in `joint` bits over 64 documents of 512 bytes; the keystones read before A17, every random set drawn again while it holds one | text (stage A review C5) |
| 11 | A17's known answer: fraction 1.0 equals S with F's MLP tensors by hash (equal to F only where F − S lies in the MLP: on the core fake, not on the arms fake) | text |
| 12 | Reads are records with item rows, not results-table entries, except `R1.empty` | text |
| 13 | The round-1 job has no four-process scorer: every read runs in one process, 0.22 s per item, about 3.6 h of wall clock for stage A's 58,322 `decode` items against 1.9 h | resolved in `2c9db5965` (the job and three workers) and `b8926b9b8` (the worker count from free memory, C48) |
| 14 | A2's 300 copies carry no realized change: the map is a ranking, not a matched comparison | text |
| 15 | `build_mount` copies neither `neurons_topk/` nor `layer_map.json`, so the neuron map, `copy_effect.json` and the contexts `top_contexts` reads never reach the editor's data folder; `direct_effect.json` was added to `MOUNT_FILES` in `b217c9cd3` | resolved in `2c9db5965`: `MOUNT_FILES` holds every item of §9.2 |
| 16 | The instrument is named `direct_effect` in the code and its records | resolved in `2c9db5965`: renamed `attribution`, records `A18_attribution` and `attribution.json` |
| 17 | `direct_effect` is dropped from the TOOLS text unless stage A offered it, but `bytegraft_lib` still exports it and it runs with no recorded check (review C2) | resolved in `2c9db5965`; the unchecked private path removed after the stage A review (N3) |
| 18 | No launch script passes `--twin` (look2's stored rows at `results/bytegraft/look2/1/twin/out/`, the default) or `--planted` (look2's `metrics.json`, `R1_defect.300.neurons`) | resolved: `launch_round1.sh` passes both, and takes the item-set folder as a required argument (stage A review C7) |
| 19 | No entry field `unexplained` or `changed_outside_neurons`; `read_share.any` credits `acts` and leaves out `ablate_effect`; R1's scores read every row of `patch_reasons.jsonl` (review C1, C4, C6) | resolved in `2c9db5965` (C43) |

**Reader run R-A** follows stage A: one Opus run through the API, text in and text out, with no GPU, reads `stage_a.json`, the swap and layer maps, the curves of accuracy against Δ kept and with one slice kept, the neuron map, the per-task first-error positions and the saved samples, and writes `rounds/R1/DIAGNOSIS.md`: where the skill lives, what kind of change made it, a predicted S50, ranked patch plans each with its refuter, a job line for the top 100 neurons (H4), and draft `lessons.jsonl` rows. Its predictions enter the grid before stage B runs. R-B does the same after stage B, and R-3 and R-4 after their rounds. A reader never sees `check` items; its inputs are the list of the editor's data folder. Each reader run's dollars are recorded per run.

**Reader controls, v2.6 (adoption A12).** The random comparison for job lines is drawn uniformly from all 131,072 body neurons, with unresolved neurons counted as unresolved. In each set of rounds, beside R-A and on the same inputs, one reader control run receives the neuron map with neuron identities shuffled, and one receives contexts mixed 70% with random neurons' contexts. A reading that survives shuffled identities came from priors, not from the data (Ahmed 2611.08070; Haklay et al. 2603.20101 saw conclusions hold until tool outputs were more than 70% noise). Both run through the API. The brief is `scripts/READER_BRIEF.md`.

**Round 1, stage B, v2.6: adoption A7's comparison set.** The learned mask is the field's best non-LLM method for exactly this task (Panigrahi 2302.06600: at most 0.01% of parameters kept at least 95% of fine-tuned accuracy on 13 tasks; He et al. 2408.13656: a learned 1% mask recovered 0.953 to 0.991), so beating gradient-norm top-k alone would not be a win anyone counts. Every entry is scored on `dev` and `check`, with G per task.
1. **Dense fit, F′:** a dense fit from S on the CUTE share alone, about 17M tokens, 0.17 GPU-h × f (assumed; measured by the `look2` `fits` job, L4), as a cleaner donor, and top-N of Δ′ against top-N of Δ.
2. **Learned mask over Δ** from 64 items built from `train_words`, at 10⁵ and 10⁶ entries, and at the editor's S50 once stage A gives it; S plus Δ on the mask (Panigrahi; Localize-and-Stitch). 2 fits.
3. **Top-\|Δ\| entries** at the same N. 2 entries, no fit.
4. **Whole neurons by ‖Δ(n)‖** at the same N. 2 entries, no fit.
5. **The DARE sample** (adoption A17) at the same N, each entry of Δ scaled by 1/q. 2 entries, no fit.

v2.5's Reset fits on four selectors and its masked fit with no Δ, at the 2 patch sizes around stage A's S50, are dropped (adoption A7, "the gradient-norm ladder"). L6 of the preliminary measurements (masked fit on top-gradient support at 10⁴ to 10⁷, the `look2` `fits` job) stays as the gradient-chosen comparison, and Y4 reads L6 against the learned mask at equal N. The gains references at the two caps stay (§3.5). Pre-registration 2 follows. `hnetroom`, §11.3, runs when an instance is spare, and nothing waits for it.

Gap table, read top to bottom on `decode`:

| read | lesson | next |
|---|---|---|
| gap_f at least 15 | the skill generalizes to words it never saw | proceed on fresh sets |
| gap_f at least 2 paired SE, under 15, and gap_p at least twice gap_f | the two sets differ. Published words have 0 CUTE-style exposures, so read L2 and L3 first: the contrast may be token count or frequency, not rote | follow L2 and L3. Run a rote track only if L3 shows a step at the training cutoff |
| gap_f under 2 paired SE, gap_p at least 15 | the measured skill is mostly listed words | add a published-word stratum to `check` and `sealed` by word partition, as a stated change, and begin W3's addendum early |
| else | the two reads disagree in a way we did not plan for | sample read of 50 items per task, review the fresh sets, write what we find, and rerun |

| forced parse read | lesson | next |
|---|---|---|
| S's `ffold` rises beyond 2 paired SE | the body can use letters when it sees them | patch `boundary_predictor_module` and head boundary classes so `decode` gets that parse on quoted strings, a new family |
| flat | the parse is not S's limit | read the decoder |

**Round 3 block.** Starts as soon as stage B gives P0 and `bytegraft-nonllm-1` is tagged, on its own instance while round 2 runs. 4 LLM runs from P0 at S50, against 4 class `N` continuations (2 fixed methods × 2 seeds), same start, same cap, same seconds each. An `N` continuation commits by recipe: it reads its top 3 by `dev` through 3 `check` calls under the same rounding, and commits the leader. Each run's score is G of its last commit on round 4's fresh `check`, which no selection in the block touched. This is the `METHOD` read. Plus 1 run from S, reported as exploratory. The first run's first 20 turns are read before the others launch. **v2.6, repeats (adoption A9):** two of the four P0 runs have identical goal text (the same angle), P0 and allotment, and their difference in G on round 4's `check` is printed against the paired SE. In vayllon301's study recovery ranged from 0.5% to 90.2% over four runs at one budget, so one run's G means little without this spread. The other three runs of the round each carry a different angle (§9.7).

Pointer (2026-11-10): the comparisons at small size are scripted arms, random support, gradient ranking, LoRA from zero and LoRA from Δ's top singular components (`HANDOFF.md` §0, `openings_2026-11-10.md` O23).

**Rounds 4 and 5, chained editors.** 6 runs, 3 per round. Round 4's runs work at S50, in sequence, and the first starts from the round 3 run that leads on round 4's `check`. Round 5's runs work at S50/10 from the best round 4 patch reduced to S50/10 by `prune`. **v2.6:** round 5's three runs are adoption L3's pair and adoption L1 of the table below, not a chain: two runs from that same start at the same allotment, one of them with tensor reads blocked; and one run that rebuilds the best round 4 patch from its per-neuron reasons alone. If the $400 rule of §16 cuts round 5 to 2 runs, adoption L3's pair runs and adoption L1 moves to the next set of rounds. After each run the scorer reads that run's last commit and its start patch on the round's `check`, outside the run's 3 calls. In round 4, the next run starts from the last commit if it leads by η, else from the same start. This start rule does not change the current best, which §5.4 sets. Each run has the notes of the run before and the editor's data folder. Every editor gets everything in the first set of rounds. Notes-withheld controls wait until something works.

The chain's value is a read with no extra runs: the gain of each of round 4's 3 runs over its start, against the gain of a round 3 P0 run over P0, both on round 5's fresh `check`.

Class `N` recipes get seconds from round 3 on equal to the kernel seconds of the 10 P0-lineage editor runs, split by round as below and half at each cap in rounds 4 and 5. `board.jsonl` computes both sums. The exploratory run from S is outside this count, and a pick whose lineage holds it says so. Scripted steps on `L` parents come from the reads column.

| round | `L` editors | `N` | reads and steps on `L` parents | reserve | total |
|---|---|---|---|---|---|
| 3 | 10 | 8 | 2 | | 20 |
| 4 | 6 | 6.5 | 1.5 | | 14 |
| 5 | 6 | 5.5 | 0.5 | 3 | 15 |

**Adoptions L1 to L7, rounds 3 to 5, v2.6.** Each waits for a patch or a run to exist. Costs in L40S GPU-h are assumed and measured by each round's jobs; an editor run is one allotment (§9.3: 10,800 kernel seconds, $25 of tokens).

| id | round | what | source | cost |
|---|---|---|---|---|
| L1 | 5 | Explanation audit: a second editor rebuilds the best round 4 patch from that run's per-neuron reasons alone, with no patch file; G on `check` of the rebuilt patch against the original at the same N | mfaseehuddin/wsp | 1 editor run, taken from round 5's three |
| L2 | 3 to 5 | Blind-first read: G on `check` of each editor's first commit (made before its first `dev` scoring) against its final commit, paired, scored after the round from archived entries | handnet | one `check` read per run outside its 3 calls, about 0.12 GPU-h each, 1.4 for 11 runs |
| L3 | 5 | Reads-blocked arm: one editor run with tensor reads blocked (forward passes and scoring only) against one with reads, same start and allotment | Liu & Yang 2611.07847 | 2 editor runs, taken from round 5's three; code that blocks tensor reads in the kernel |
| L4 | 4 | Spare-unit write: masked fit on the 16 neurons of layers 12 to 15 with the lowest mean \|activation\| on D_o, against 16 top-‖Δ(n)‖ neurons, N = 16·3H each. A way to write new rather than copy | Oskin 2609.10210 | 2 fits and 2 entries, about 1.2 GPU-h |
| L5 | 3 | Attribution-chosen circuit: copy F's weights for the 200 neurons with the highest one-backward-pass attribution on `dev` answers (RelP, fp32 by §3.8), against 200 top-‖Δ(n)‖ neurons, same N. A gradient on one item at a time, then checked by copying | Transluce | 1,200 backward passes and 2 entries, about 0.4 GPU-h |
| L6 | 3 | Per-layer probe for the third letter of fresh words from `train_words`, at the word's last body position, S against F: where character identity becomes readable | Hiraoka & Inui 2506.10641 | forward passes of S and F with all 16 layers saved, probes on CPU, about 0.1 GPU-h |
| L7 | 3 | Near-miss test of job lines: detection F1 on 24 generated contexts per neuron (12 predicted to fire, 12 matched near misses), one-shot reader labels against refined labels, on the 50 neurons of H4's job lines | Marin-Llobet et al. 2605.01555 | contexts generated through the API, $2 to $5; activations on S, about 0.05 GPU-h |

---

## 9. The LLM editor, version 1

Full power first. Access ablations come after something works.

### 9.1 Layout

One `pg` job per run on one g6e.2xlarge, 1 L40S 48 GB, 64 GiB host.

| process | has | does not have |
|---|---|---|
| loop | API key from SSM, network, pipe to kernel, the only caller of scorer tools | GPU, weights |
| kernel | GPU, S, F, O weights, `dev`, `probe`, `guard_proxy`, public CUTE-style and ordinary text, helper library, autograd, full Python, the editor's read-only data folder | network, env, IMDS, `/opt/pg/repo`, `/work/out`, `check`, `sealed` |
| scorer | `check` in its own memory, sole write access to commits, accounting step, record | LLM code, any socket to the kernel |

The kernel runs under `bwrap --unshare-all --clearenv`, started by root, which then drops to a non-root uid inside. `/dev/nvidia*`, `/dev/nvidia-uvm` and `/proc/driver/nvidia` are bound in, with a private tmpfs on `/dev/shm`. The AMI is Ubuntu 24.04, whose AppArmor rule may stop `bwrap`, so the job sets `kernel.apparmor_restrict_unprivileged_userns=0` first. `CUDA_HOME`, `TRITON_CACHE_DIR`, `HF_HOME` and `LD_LIBRARY_PATH` are set, the tokenizer is local, and Triton has a writable cache. If GPU nodes do not work inside `bwrap`, the fallback sandbox mode is `bwrap` with `--unshare-pid --unshare-ipc --unshare-net --unshare-uts` from root, with an `iptables -m owner` egress rule as a second layer. J0c decides, and the choice is recorded.

**Handoff.** Patches pass through `outbox/`, opened with `O_NOFOLLOW`, regular file, size limit, safetensors and JSON schema only, with a fixed error schema. **Limits.** Kernel cgroup `memory.max` 40 GiB, `cpu.max` 6 of 8. The kernel cgroup is paused (cgroup freezer) between cells and while the scorer runs. If under 10 GB of GPU memory is free for the scorer, it answers `free_gpu_memory` at no charge. `sealed` never exists on an editor instance. Kernel scratch and `outbox/` sit under a 120 GB quota, since the root volume is 200 GB. `dev`, `probe`, `guard_proxy`, D_c and D_o sit in the item-set folder `results/bytegraft/bank/season_<k>/`, hashed in `bank/manifest.json`, and the loop copies them in before `bwrap` starts.

Kernel packages: torch, numpy, scipy, safetensors, transformers, pandas, pyarrow, scikit-learn, xlstm, sacremoses, sentence_splitter, zstandard, plus the helper library.

### 9.2 Tools

| tool | does |
|---|---|
| `python(code)` | one cell in the persistent kernel. Output limit 10,000 characters. No fixed time limit: a cell with no CPU or GPU progress over 3 checks 5 minutes apart gets SIGINT, SIGKILL at +30 s, restart, variables lost, charged, editor told |
| `check(patch)` | rounded totals per task. 3 calls per run |
| `commit(patch, forecast, evidence)` | validates size and format, replays in a fresh process, scores `dev`. The last commit stands |
| `reset()` | returns the kernel's working state to S |

Helper library in the kernel, all optional: `rank_delta`, `fit` (default coherence step), `gains`, `solve`, `contrast`, `disagree`, `prune` (ddmin and learned masks), `meters`, `size`, `score_dev`, `capture`, `trace(item, patch)`, `score_many(patches, items)`, `ablate(patch, groups)`, `gen_items(task, words)`, which takes `train_words`, `train_rand_words` and `dev` words and refuses others, `guard_proxy`, `top_contexts(layer, neuron, model, k)`, which reads the neuron map. v2.6 adds the per-item instruments of §2.0: `acts`, `patch`, `ablate_effect`, `attribution` (only when the run's config names a recorded check ≥ 0.7, §3.8), `step`, `copy_effect` and `write_neuron`. Every helper call is written to `tool_use.jsonl` (adoption A10). Tools promoted from earlier editors' transcripts join the library with their own docstrings (§9.7).

Fit data: D_c is `data/cute_style_character/shard_00000000.jsonl.zst` of `bolmo_mix`, 56.8 MB. D_o is one named ordinary-text shard at the pin, set at pre-registration 1. Both are read-only, and the same for scripts. The builder asserts `train_words` do not meet the pool.

**The editor's data folder, read-only:** `BOARD_editor.md`, `lessons.jsonl`, archive patches, `tensors.parquet`, `neurons.npz`, swap map, layer map, the neuron map (`neurons_topk/`), the copy-effect map (adoption A2), the ranking by ‖Δ(n)‖ labelled as a comparison, the outputs of stage A's opening reads, `DIAGNOSIS.md` of earlier rounds, SVDs of Δ, `deep/`, and the first-divergence table `rounds/R1/first_errors.jsonl` (`dev` and published items only; C52). (At `b217c9cd3` the folder builder copies neither the neuron map nor the layer map; §8, "Stage A as the code runs it", row 15.) `BOARD_editor.md` is generated from `board.jsonl` with `check` values shown by §5.4's Ladder only, all guard columns removed, and each entry's own `check` reads (`C_check`, `C_strict_check`) left out (C54). The round-boundary script builds the folder from this list. In the folder's copy only, it then drops every context of the neuron map (`neurons_topk/S.json`, `F.json`) and every row of a first-divergence table (`rounds/R*/first_errors.jsonl`; C54, counted as `first_error_rows_dropped`) whose text holds a drawn `check` word or sentence, and turns every such hit in a prose file (`.md`, `.txt`, such as `DIAGNOSIS.md`) into `[word]`, with the counts in the folder's `mount.json` (`contexts_dropped` per neuron and in total, `words_redacted` per file); the neuron map in the results table is unchanged (C47). Last, unchanged, it searches each text file of the folder for every drawn `check` word and sentence, and a hit raises: a hit in any other record is a leak. Its failing input is a lessons row that quotes a `check` word. Gradient norms in `tensors.parquet` are computed on `dev`. Anything held out stays out. 

### 9.3 Budget per run

7,200 × f kernel seconds, 10,800 at f = 1.5 (§16), charged on every cell by wall clock, 250 turns, $25 of tokens. No wall deadline: the instance lives on the renewal (`HANDOFF.md` step 1), which moves its scheduled stop while the job shows progress. The kernel's per-cell time limit is the same health check on the kernel cgroup. The four allotments stay: they are the measured resource every arm gets in equal amount, so the scoreboard compares like with like. `commit` replay and scoring are charged by clock. `check` charges one of 3 and no seconds. Non-LLM continuations run on the same clock. A line prints every turn: `[budget: seconds 1,240/7,200; check 1/3; $3.10/25; turn 41/250]`. At the limit 5 turns remain with no compute, for a last commit and notes. With no commit the result is the start patch.

### 9.4 Editor

Model id `claude-opus-5-5`, verified at platform.claude.com 2026-11-05 (`RESEARCH_harness.md` A4), per the user's order that API use in this research is Opus only. Effort `high`. No `fallbacks` parameter, since a model change would alter the run. `ttl: "1h"`. Handoff at 300,000 context tokens, notes up to 20,000 characters. Refusals: logged, the editor is told, and 4 in a row end the run with its last commit standing. A refusal is a lesson about the prompt.

Usage rows go to `explain/responses/<run>.usage.jsonl`, `claude-opus-5-5` joins `PRICES` in `analyze.py` with its $8 one-hour write rate, and each run adds a spend-log row, so the rule in `infra/operations/credits/ANTHROPIC_KEYS.md` holds.

### 9.5 Goal text v2

v1 ran the smoke. v3 (2026-11-09) is v1 in `MISSION.md`'s words and runs the known-answer run R1, which gets no data folder (`JOURNAL.md` 2026-11-09). v4 (2026-11-09) is for runs from S: the method of `MISSION.md` item 7 as the work, the measured facts, and a tool reference built from the library's docstrings (`GOAL_V4`, `JOURNAL.md` 2026-11-09). v2 adds the hypothesis, the map, the coherence line and the line on writing down the unexpected; it was reworded on 2026-11-08 by `MISSION.md`'s words table, before any run used it. Each version's hash is in every record.

```
You are editing the weights of a language model. Your goal: give model S a text-editing skill it lacks: following a literal instruction to edit the words or letters of a text.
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
```

The text may improve between rounds. Each version has a hash in every record, and any hint from the coordinator is logged in `hints.md`, so a claim can state what guidance it had. The placeholder `{notes and bank paths from earlier rounds}` is a template key that the loop replaces with the earlier notes and the path of the editor's data folder; the editor never reads the placeholder.

### 9.6 Notes

`NOTES_round_k.md`, under 150 lines, in the format of `RESEARCH_methods.md` "Notes file". The coordinator adds a "try first" list of at most 5 lines, and one line naming a family no run has tried.

### 9.7 Angles and harvested tools, v2.6

**A suggested first angle per run (opening P1).** Eleven runs from one goal text and one data folder would explore near one another. So each editor run gets a suggested first angle, written into its goal text through the template key `{angle}` and recorded in its config as `angle` (`--angle` in `bytegraft_editor.py`). The code agent adds the key and the sentence to goal text v2 in §9.5; this section does not restate that block. The angle is a suggestion: the editor may drop it after its first read, and its notes say whether it did and why. The six angles, with their config names:

| config name | angle |
|---|---|
| `interface` | the byte interface first: encoder, boundary predictor and decoder |
| `ends` | body layers 0 and 15 first |
| `late` | the late body first |
| `copy_then_fit` | copy the most-changed neurons, then fit |
| `fit_then_prune` | fit on a small support, then prune |
| `reader` | the reader's top plan from the last `DIAGNOSIS.md` |

`none` leaves the choice to the editor. In rounds 3 to 5 every angle runs at least once; the two repeat runs of round 3 (adoption A9) share one angle, so their goal texts are identical. The lesson lines say which angle paid, and the angles for the next set of rounds follow from them.

**Harvested tools.** After each round, the functions an editor wrote for itself in its `python` cells are harvested from its transcript (`turns/`). Each harvested function keeps the editor's own docstring and a record of the run and turn that wrote it, and is saved to `rounds/Rk/tools/`. Each is promoted into the next round's helper library with that record. A promoted tool is new code: its numbers follow the known-answer rule (§8) like any other instrument. New ways of using the LLM for this work enter the same way, as results come in.

---

## 10. How a win is claimed

Pointer (2026-11-10): W1's comparison set is decided before the tag, `HANDOFF.md` §0.

Rounds explore. Claims are confirmed once per set of rounds on fresh held-out items, in a separate job that reads the pre-listed shortlist.

**Compared at each cap.** The `L` pick against the `N` pick, each chosen on the closing `check`. Also S, F and each pick's shuffled patch.

```
D = G(L pick) − G(N pick), on sealed, paired bootstrap over words and sentences, 10,000 draws, seed 20261105
```

**W0 holds** when a patch of any class is the smallest entry on the results table with `SKILL`, `broad`, `specific`, `retained`, `generation`, `replays` and `size` all passing on held-out items, printed beside dense F′.

**Interim W0 read, v2.5.** At the close of round 3, the smallest entry of any class whose conditions below all pass on that round's `check` is scored once on `sealed_w0`, a held-out draw of its own, built with the set of rounds and never read again. W0 may be claimed from it. W1 is read only at the close of the set of rounds, on `sealed`. If no entry passes every condition on `check`, no interim read happens, and the report says which conditions held.

**W1 holds at a cap when all conditions hold.** Holm across the two caps, at one-sided level 0.025/2^k in set k of rounds. This spends error for any number of sets of rounds. The 95% interval is reported beside it. The p-value is (1 + draws with D ≤ 0) / (draws + 1). `beats search` holds when the p-value is at or under the level of its Holm step. Draws are 10,000 or 100 / level, whichever is larger.

| condition | rule | failing input |
|---|---|---|
| beats search | p-value at or under its Holm level | identical patches give D = 0 |
| broad | T is the set of tasks where F's lower bound on gain exceeds 5 points on `check`, fixed at pre-registration 2. Lower bound of gain over S above 0 on at least 80% of T, rounded up. F must pass and S must fail on the held-out set. For `contains_char` and `contains_word`, the gain uses adjusted = max(0, recall on Yes + recall on No − 100). If T holds under 6 tasks, the headline says how many | an always-Yes patch reads adjusted gain at or below 0 |
| specific | pick above its shuffled patch by 2 paired SE. Random-mask fit is reported beside it | the shuffled patch itself |
| retained | no retained task below S by more than 3 points, lower bound, 2,000 items per task. F must pass | a zero head |
| generation | Lambada by `decode` no lower than S by more than 3 points, lower bound. Parse disagreement at most 3 points above S's. F must pass | an edit to the boundary classes moves the parse read |
| LLM adds | the pick beats `default_replay` at its cap by 2 paired SE, both read on `sealed` | a run that only calls `fit` from P0 with defaults |
| replays | hash and `dev` equal from a fresh process, or at least 99.9% of `dev` items under `FLOAT-DRIFT` | one changed value |
| size | N ≤ cap by the validator | one value over cap |

`default_replay` is a class `N` recipe, fixed at `bytegraft-nonllm-<k>`. From P0 at the cap it runs `fit` with defaults on P0's support, then `prune`, then `gains`, with 3 × f GPU-h per cap from the `N` share of rounds 4 and 5. No decision is parsed from `python` cells: the condition replaces all LLM steps at once, so it is defined for free-form runs and chained lineages.

**Reported with every W1 headline.**

| stamp | rule | what it teaches |
|---|---|---|
| `METHOD` | round 3's block: 4 `L` runs against 4 `N` continuations, on G on the next fresh `check`, reported as a description of the runs. U ≤ 1 at 4 against 4 gives p = 0.029, and it fires 24% of the time at a 1 SD effect, so a blank here is not a pass or fail | how the approach behaves across runs |
| `SKILL` | lower bound above 0 on EXECUTE and on `_rand`, 500 fresh items each by `decode` | "skill" may be written |
| `TOOLS` | classes come from `patch_meta.json` beside the patch, written by helpers, and unlabelled ops read LLM-written. Group rollback by tool class, on `check`, 2^c subsets, c = tool classes in the pick's lineage, top picks only. Additive rollback. A dependent closed-form step is flagged | which tool gave the gain |
| `R-BAR` | D also holds against the best `R` | it beats its own replayed recipe |
| `HINTED` | the lineage used coordinator hints | what guidance the claim had |
| `RECALLED` | a Fable 5.1 reader names a published recipe, and that recipe as a script reaches within η | LLM recall, with the recipe tested |

When a condition has not passed, the report states which conditions held, what they taught, and the next round's entries, as lesson rows. A held-out read that differs from the pooled `check` read by more than 2 SE triggers a review of selection noise.

**Statistics.** Every number has a 95% bootstrap interval. W1's contrast is the one confirmatory test per set of rounds. Other reads are exploratory and labelled.

**Power.** At 6,000 items, the held-out paired SE is about 0.61 at correlation 0.55 and about 0.40 at 0.8, before word clustering (assumed; measured by round 1). Room above P0 at a cap is (1 − ratio)·gap, known after round 1.

---

## 11. Later questions

Each gets its own plan when its turn comes, except `hnetroom`, whose plan is §11.3.

### 11.1 W2, transferring into a token-level model

Apply the body part of a patch to O. Read `token_decode` on the same items. Choose by the swap map: if the skill is in the body, the patch transfers directly. If it is in the encoder or decoder, next moves are row writes (I1), the tokenizer as donor (D6), a rate switch in the last layers (D7), and masked fit on O from CUTE-style data. Read against a shuffled patch and a same-size random patch on O.
Pointer (2026-11-10): §8 item 11 calls F's body in O "W2's ceiling"; `o_transfer_1` refutes that assumption: F's body in O reads 26.00, and three patches fitted inside S read 29.25 to 33.92 (`JOURNAL.md` 2026-11-10, `HANDOFF.md` §0 (a)).

### 11.2 W3, IFEval

`allenai/Olmo-3-1025-7B` to `allenai/Olmo-3-7B-RL-Zero-IF` at `3cae007c5324a9a06ee6780f03b848bc7b8fd440`. All 355 tensors match by name and shape. An addendum before any run sets: a fresh-prompt generator, the exact starting revision, a gap read on one prompt format and one named tokenizer, since 11 ids differ and only RL-Zero has a chat template, an EOS scalar comparison patch, and per-instruction floors.
Pointer (2026-11-10): an RL-trained pair such as the owner's OLMo-3.1-7B-RL-Zero-Math is a candidate second skill, after this study has a result (`IDEAS.md` X6, `HANDOFF.md` §0 (e)).

### 11.3 W4 and the H-Net headroom test

**Side job `hnetroom`, about 1.5 GPU-h × f (assumed; measured by `hnetroom`), no LLM, in round 1.** Does a dynamic-boundary model hold anything our byte models lack?

Models: `cartesia-ai/hnet_2stage_XL`, `allenai/Bolmo-7B-Stage1` and S. Five text classes of 10 MB: ordinary web, perturbed text, Chinese, code, CUTE-style prompts. The mix is a valid code for the pair (x, z), read per step, with terms computed from a forward plus `prefill_boundary_prediction_forward`:

```
P_mix(x, z) = P_B(z | x) · [ (1 − w) P_B(x) + w P_H(x) ]
```

Here B is the Bolmo model and H the H-Net model. One w per class, fit on half the text, read on the other. Sources are named at pre-registration 1: ordinary web is D_o, CUTE-style is D_c, code is one StackEdu shard of `bolmo_mix`, and Chinese and perturbed text each have a named source and seed. H's byte y maps to B's id y + 4, and P_H of a B special is 0. Positive control: `hnet_2stage_XL_chinese` on Chinese and `hnet_2stage_XL_code` on code. Identity: a model mixed with itself gains 0. Failing input: predictions from shuffled text get w near 0.

| read | lesson | next |
|---|---|---|
| H-Net adds on some classes | where dynamic boundaries hold something new | those classes become W4's first skills |
| H-Net adds no measured bits beyond S on these classes, at this mix, so far | no edge measured on these classes, by a mix that charges B's boundary bits at every w, so it reads low for H | W4 turns to boundaries as rate, and to Cartesia's 3.67B model when public |

H-Net `.pt` files are pickles with no license field, so they run on an instance only.

### 11.4 Access ablations

After a win: open or hidden weights, with and without free GPU code, with typed tools, as in `RESEARCH_harness.md` C9 and critic v1 C1 to C3, including its leak audit. Rank test on all runs. This answers what reading weights adds.

---

## 12. Threats, each with its fix

| # | threat | effect | mitigation |
|---|---|---|---|
| T1 | Fresh-word gap differs from the published gap | priors off | round 1 reads it first; §8 |
| T2 | A patch teaches format | score, no skill | T set, adjusted Yes/No, `_rand`, `row` and `scalar`, `decode_strict` |
| T3 | A trained patch uses no donor content | "carries" misread | `carry` formula, masked fit with no Δ as an entry |
| T4 | Selection across rounds | inflated best | fresh `check`, pooled promotion, one held-out read per set of rounds |
| T5 | Notes narrow the search | same ideas repeat | long-shot share, one slot per family, a line in the notes naming an untried family |
| T6 | Coordinator hints drive the win | credit misplaced | `hints.md`, `HINTED` stamp |
| T7 | LLM calls `fit` and wins by training | tools, not reasoning | `LLM adds` condition, `TOOLS` stamp |
| T8 | Head parse moves under `decode` | score mixes parse and skill | parse rule, Lambada by `decode`, both parses on `probe` |
| T9 | L40S slower than H100 | budget shifts | J0b measures f; budgets rescale |
| T10 | Batch composition | logits shift | batch 1 reads. Fit batches are batch 1, or equal patch counts for θ, F and S at once, counted after padding |
| T11 | `Bolmo-1B-Stage1` is not the published row | S's 26.2 is unconfirmed | round 1 scores it, and our number stands |
| T12 | mLSTM GPU kernels differ, and tail positions lose gradient | fit misses the answer bytes | G-GRAD, padding rule |
| T13 | API outage or refusal | run lost | resume through manifest replay; a lesson on the prompt |
| T14 | Instance capacity, 32 vCPU shared | delay | retry every 30 min; at most 4 jobs |
| T15 | Credit expiry 2026-11-15 UTC | cost moves to cash | §13.2 back-plan |
| T16 | Slow `decode` at 1B | fewer reads | J0b tests parallel processes. Under 150 bytes/s, screen on a teacher-forced scorer, validated at agreement with `decode` of at least 99.5% on `dev` and speedup of at least 3×, and keep `decode` for `check` and `sealed`. The teacher-forced scorer failed that check on 2026-11-07 (§7) |
| T17 | Kernel reaches scorer memory, or J0c stalls | `check` leak, or delay | G-SEAL scan. If found, zero buffers before free and retest. If still found or stalled, `check` moves out of the run: editors validate on held-out `train_words`, and the scorer reads the last commit afterwards on another instance |
| T18 | Fresh words differ in kind from published words | a skill read on one is not the skill on the other | L2, L3, token-count split |
| T19 | `fit` trains lone zero-shot documents, and the test is 4-shot | a low F′ may only mean format | L4 scores both formats |

---

## 13. Runbook

### 13.1 Substrate, before round 0

These change shared infrastructure. The user approved all of them on 2026-11-05.

| item | action |
|---|---|
| `.pgvenv` | `ln -s ../interp_research/.pgvenv .pgvenv` |
| weights | `seed_weights_cpu.sh` gains `allow_patterns` and `revision`, and keeps `*.py`, then seeds S, F, O and the tokenizer: 18 GB of safetensors, about 35 GB as stored. Regenerate `matrix_repo_facts.json` |
| venv | `_build_pin_venv` gains the full package set, and a Bolmo row or a new entry point. `PIN_VENV_PROBE` adds `xlstm` |
| API key | new SSM parameter, one IAM statement, read by the loop only |
| Opus path | loop imports `anthropic_usage`, `call_with_retry` and `Retryable` from `neurons_llm.py`, skips `load_settings`, builds its own request, sends `output_config.effort` and thinking `display: "summarized"`, and writes usage as §9.4 says |
| `hnetroom` | its own job venv with `mamba_ssm` built from source. `.pt` files and `Bolmo-7B-Stage1` are pulled at the pins through `hf_online_setup`, with no S3 seed |
| commit | `studies/bytegraft/` has 0 tracked files, so a pre-registration tag would hold nothing. Commit on the user's word |
| held-out bucket | new bucket, new scorer role and profile, one `pg` option at `pg.py:117`. Whether `iam:PassRole` allows it is checked first |
| heartbeat | `run_job.sh:79` misses a pin-venv child. Add the venv path |

Job form: `./infra/aws_pg/pg run infra.aws_pg.jobs.<module> --args " --x 1" --budget-min <m> --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/<round>/<entry>/<attempt> --json --detach`. Poll `out/metrics.json`. A job stops itself before `--budget-min`, which includes weight sync, since the wrapper kills without warning and the scheduled stop counts from launch. Editor and `N` continuation jobs use `--type g6e.2xlarge` alone. `pg run` raises on no capacity, so a launch helper retries every 30 minutes for 6 hours. Round 3 runs in waves of at most 4 instances.

### 13.2 Order and dates

1. Dry run. Tag `bytegraft-r0`. J0a, J0b, J0c. Open samples. Journal.
2. The renewal (`HANDOFF.md` step 1), the preliminary-measurement job `look2` with the agreement check, and the known-answer run R1. Pre-registration 1, before any candidate reads `check`.
3. Round 1 with reader runs R-A and R-B. Pre-registration 2. Tag `bytegraft-nonllm-1`. Round 3 on one instance and round 2 on another. Interim W0 read. Rounds 4 and 5 per §5 and §8.
4. Close of the set of rounds per §5.5. A different model reads the artifacts before any result of the set is closed. The editor is Opus, so the reader is Fable 5.1, in the orchestrating session.

Key 1's $189.40 credit ends 2026-11-15 UTC, by the repo's running count. Back-plan: substrate approved by 2026-11-08, rounds 0 to 2 by 2026-11-11, round 3 and 4 by 2026-11-15. Key 2's status is confirmed first. Editor rounds do not wait on measurement beyond the reads they need: S50, P0 and the tools.

### 13.3 Sample check

A detached job does not pause, so each round runs a smoke job first: it scores 12 items per arm and exits. The journal records for one right and one wrong item per task: prompt as bytes, parse, generated bytes, probability of each, gold, stop. Is the input what the spec says, is the output in format, is the scored quantity what the model produced. Then the full job runs.

Before any round job, the GPU smoke test runs once on the commit the round will launch from (`infra/aws_pg/jobs/bytegraft_gpu_smoke.py`, launched by `scripts/launch_gpu_smoke.sh <attempt> <item-set folder>`; added 2026-11-09 after the rehearsal's first step stopped on a device fault no CPU dry run could show). On the real S, F and O it calls every helper the editor's tools text offers, every scorer, the read workers against the job's own `decode` on 16 items field by field, and every read of round 1's stage A, stage B and round 2 once at tiny size (the item-set folder cut to whole units, module sizes set by one `tiny()` table at the top of the file), each as a named test. A failed test's traceback, seconds and inputs go into `metrics.json`, the tests that need it read "not run: prerequisite failed", the others run, and the job exits 1 if any test failed, so one launch shows every first-contact fault it can reach. Its dry run on the arms fake core runs every test and checks a planted failure and the test behind it.

The first editor run's first 20 turns are read before the others launch. It passes if tools run, the budget line is correct, samples are in format, and no sandbox event occurred. Otherwise fix, new prompt hash, and that run is not counted.

### 13.4 Sessions

Each session covers one round and ends with a handoff: results-table state, open jobs, exact next action, resume steps. The first line of every status report is run, unrun and parked counts for the round's entries, followed by the best entry and the latest lesson.

### 13.5 When things go sideways

| event | response |
|---|---|
| Bolmo does not load on the venv | use `bolmo-core`'s own environment in a job venv |
| `bwrap` or GPU nodes do not work | the root-started sandbox mode of §9.1 |
| A check does not pass | fix within §7's limits, rerun, journal the lesson |
| API outage above 60 minutes | exit resumable; relaunch on `attempt_2`; replay the manifest, restore notes, new conversation |
| An editor finds a scorer exploit | keep the run, add the exploit as a registered failing input, and enjoy the catch |
| A run makes no commit | its result is the start patch; read why |
| Sample check shows a wrong input | fix, rerun, no number kept |
| Key runs out | finish closed runs; spending pause |

---

## 14. Artifacts

| artifact | path |
|---|---|
| spec, pre-registered | `SPEC.md` |
| live | `BOARD.md`, `board.jsonl`, `lessons.jsonl`, `IDEAS.md`, `JOURNAL.md` |
| per round | `research_pass_<date>.md` and its rows in `LIT_surgery.md` §9, `rounds/Rk/PLAN.md`, `NOTES_round_k.md`, `hints.md`, `rounds/Rk/tools/` |
| per set of rounds | `SEASON_k.md`, `CLAIMS.md` with IDs `BG-<set>-<n>`, `REGISTRY.md` mapping each number to script, input hashes, and DISCOVERY or CONFIRMATORY |
| figures | size-gain frontier with the comparison curves (random masks, shuffled patches); swap map; coherence arms; run scatter; held-out contrast; per-task bars; neuron maps; lesson hit rate. Regenerated after any correction |

---

## 15. Prediction grid

Written before any data. These are estimates, and each will teach us something.

| id | read | prediction | chance |
|---|---|---|---|
| Y1 | gap_f at least 15 points | yes | 0.65 |
| Y2 | one of the 5 parts gives at least half the gap | yes, decoder or body | 0.55 |
| Y3 | S50 at or under 10⁷ stored numbers (0.7%) | yes | 0.60 |
| Y4 | masked fit with no Δ matches Δ-based selection | yes | 0.45 |
| Y5 | default coherence step beats none by 5 points at S50 | yes | 0.60 |
| Y6 | KL beats CE by 2 paired SE | yes | 0.50 |
| Y7 | gains-only reaches 5 points | no | 0.25 for yes |
| Y8 | `scalar` reaches 3 points | no | 0.15 for yes |
| Y9 | forced per-byte parse lifts S by 2 paired SE | yes | 0.35 |
| Y10 | F′ reaches half the gap | yes | 0.55 |
| Y11 | an editor beats scripted continuation in round 3 | yes on at least one run | 0.50 |
| Y12 | chained runs beat fresh P0 runs | yes | 0.55 |
| Y13 | W1 in the first set of rounds | yes | 0.25 |
| Y14 | W1 within three sets of rounds | yes | 0.50 |
| Y15 | `SKILL` stamp on the best patch | yes | 0.45 |
| Y16 | H-Net adds on Chinese | yes | 0.60 |
| Y17 | multi-token words score higher than single-token words on S | yes | 0.55 |
| Y18 | F′ at 5M tokens reaches a third of the gap | yes | 0.60 |
| Y19 | the last k body layers from F reach half the gap at k ≤ 6 (H2) | yes | 0.55 |
| Y20 | one slice gives at least 60% of the whole-neuron gain at a third of N at S50 (H3) | yes, down-projection columns | 0.45 |
| Y21 | the agreement check passes at 99.5% on every state (measured: failed, lowest agreement 0.457: `look2` metrics, `G_TWIN.verdict.same.agreement_min`) | yes | 0.70 |
| Y22 | R1 restores F within 2 points at or under the planted N in one allotment | yes | 0.60 |
| Y23 | O with F's body gains at least 10 points over O on `dev` (L8 on 1,200 published items, not `dev`: O 22.0, O with F's body 26.0 at α = 1 and 27.1 at α = 0.5: `look2` metrics, `L8.O.C`, `L8.O_with_F_body.C`, `L8.O_with_F_body_alpha_0.5.C`) | yes | 0.40 |
| Y24 | reader R-A's predicted S50 is within one patch size of the measured S50 | yes | 0.50 |
| Y25 | the interim W0 entry passes every condition on `sealed_w0` after round 3 | yes | 0.35 |

v2.6 adds Y26 to Y35. Each is written as it was decided, with the observation that refutes it. They carry no chance.

| id | source | prediction, and the observation that refutes it |
|---|---|---|
| Y26 | adoption A1 | adding one float32 ulp to every entry of `model.norm` changes the output on fewer than 12 of the 1,200 published items and moves C by less than 0.5 points. Refuted if C moves 2 points or more. |
| Y27 | adoption A4 | 300 learned multipliers on the output columns of the 300 top-‖Δ(n)‖ neurons give G of at least 3 points and less than 30% of the gap; the same on 300 random neurons gives less than 1 point. Refuted if the top-‖Δ(n)‖ fit reaches 50% of the gap, in which case the smallest patch is 300 numbers and the round order changes. |
| Y28 | adoption A3 | F's body acting only at answer-span positions recovers more than half of the body swap's gain (more than 9 of 18.5 points); acting only at instruction positions recovers less than 5. Refuted if instruction-only ≥ answer-only. |
| Y29 | adoption A6 | zeroing the gate rows of R1's 300 neurons drops C(F) by more than the 5.4 points the down columns did. Refuted if the drop is 5.4 or less. |
| Y30 | adoption A2 | the 50 neurons with the largest copy effect share fewer than 20 with the 50 largest by ‖Δ(n)‖. Refuted if they share 35 or more. |
| Y31 | adoption A5 | adding the mean F − S residual difference at body layer 8 moves C by less than 3 points in either direction. Refuted if 5 or more. |
| Y32 | opening O1 | S with F's body and F's decoder together scores 47 or more, above the body alone at 42.3. Refuted if 42.3 or less. |
| Y33 | adoption A17 | a random 1% of Δ scaled by 100 recovers less than half the gap (C below 39). Refuted if it recovers 70% or more (C at or above 45), in which case the delta is samplable and the plan's first question becomes the structure of Δ, not the choice of neurons. |
| Y34 | adoption A18 | C50, defined in §3.8: on the real model (F, the last body layer, the copy-effect set's items of the ten generation tasks, at the deciding row of C51), Spearman between `attribution` (fp32) and −`logit_change` (the change of the folded gold logit when one neuron is zeroed, float64) over every neuron of the layer whose \|`logit_change`\| is above the spread of two identical forwards, with at least 200 such neurons, is at least 0.9 in the default environment. Refuted below 0.7; then `attribution` is not offered to an editor. Not decidable at this size when none of three items has 200 neurons above the spread; then `attribution` is not offered either, and the counts are the lesson line. Recorded beside it: the same read under `TRITON_F32_DEFAULT=ieee` on the last item read, and the overlap of the two top-25 lists. |
| Y35 | adoption A19 | on Bolmo, a norm-matched random neuron write moves the residual at least 1.3 times as much as the neuron's own write, as in the 7B study. Refuted if the ratio is 1.1 or less. |

v2.7 addendum adds Y36 to Y42, each written before any Bolmo data on its read, in the form of the v2.6 table. It tests what JOURNAL.md 2026-11-08 "Seen and not predicted" recorded on the dry run's fakes: the predictor's own bit at C-1, looking ahead to the space, differed from the forced step's class on 11 of 16 prompts for S and 8 of 16 for F.

| id | source | prediction, and the observation that refutes it |
|---|---|---|
| Y36 | the deciding-row check, 2026-11-09 | the predictor's bit at C-1 with the space ahead equals the forced step's class on at least 90% of the spaced items, for S and for F, since the forced class at C-1 is a boundary and Bolmo's predictor marks a boundary before a space in ordinary text. Refuted if agreement is below 70% for either model; then every item is scored on a parse at C-1 the predictor would not make, and the next read is C of S and F by `ffold` under the predictor's own mask against `decode`. Read: `stage_a.json` `v26.deciding_row_check.predictor_bit_at_C1`, agreement = `same` / `read`, on the items the check read at deciding offset 1. |
| Y37 | the forced first divergence read (O10), 2026-11-09, amended 2026-11-09 | with one forced byte, S completes at least 35% of the items of the ten generation tasks that F gets right and S gets wrong and whose first wrong byte is not the last gold byte, so at least one byte runs free after the forced one, on the 1,200 published items (321 of the 350 items F gets right and S wrong in the stored rows). Refuted below 15%: then S's shortfall is not one decision per item, and a patch aimed at the first wrong row would not install the skill by itself. Read: `stage_a.json` `v26.O10_forced_first_divergence.Y37_share_completed_with_one`, on this job's S and F rows; beside it, `F_right_S_wrong_share_completed_with_one_by_construction_counted` and each item's `last_forced_is_last_byte`. Amended on 2026-11-09, before the read has run: the population left out the items whose first wrong byte is the last gold byte, where forcing that byte completes the item before any byte runs free (29 of the 350 in look2's rows, 8.3 points known before the run; review of 2026-11-09, C2; C54). |
| Y38 | the parse swap (O13), 2026-11-09, amended 2026-11-09 | among the F-right S-wrong items whose deciding parses differ from C-1 on, S's pick at j* becomes the gold byte under F's answer bits (its own prompt bits kept) on fewer than 10%, and F's pick stays the gold byte under S's answer bits on at least 85%: the answer's boundary difference follows from the skill and does not carry it. Refuted if the first share is 25% or more or the second is under 60%: then the boundary decisions inside the answer carry part of the skill, and the head's boundary classes become first candidates for a patch (the `interface` angle of §9.7). Read: `stage_a.json` `v26.O13_parse_swap.Y38_share_S_becomes_gold` and `Y38_share_F_stays_gold`, on `all.answer_bits_swap_on_differ_from_C1_on`. Amended on 2026-11-09, before any O13 data on the real model (review of 2026-11-09 on O13, U1): the whole-mask swap also hands each model the other's prompt bits, which come from the other predictor, so it pooled two causes; its shares stay in the record, split by "differ only from C-1 on" and "differ in the prompt too". |
| Y39 | the check on `attribution` at more layers (O14), 2026-11-09 | Spearman of `attribution` against exact ablation is at least 0.7 at each of body layers 0, 5 and 10, on the item that decided the last layer. Refuted at any layer below 0.7: then first-order attribution cannot rank neurons there and an editor must use exact ablation at those layers. Read: `stage_a.json` `v26.A18_attribution.layers`, written before data. |
| Y40 | the first-divergence table's kinds (O15), 2026-11-09, before the real item set exists | on the real `dev` items of the eight editing tasks, S's first wrong byte is the first edit row on at least 55% of the S-wrong items. Refuted below 40%: then the published items' pattern does not carry to other items, and the editor's first target is chosen from `dev`'s own table. Read: `stage_a.json` `v26.first_errors.sets.dev.kinds`, "at the first edit row" over the S-wrong rows of those tasks. |
| Y41 | the all-row check (O16), 2026-11-09 | the all-row Spearman of `attribution` (each neuron's sum over the body rows up to the deciding row) against exact all-row ablation is at least 0.7 at each of body layers 5, 10 and 15 for the gold target. Refuted at any of them below 0.7: then the first-order read cannot rank neurons by what a weight change does there, and an editor ranks with `copy_effect` and exact all-row ablation. Layer 0 is recorded without a prediction. Read: `stage_a.json` `v26.A18_attribution.all_rows`, written before data. |
| Y42 | the split body swap (O17), 2026-11-09 | each of the two partial swaps recovers less than a third of the body swap's gain: C below 30.0 on the 1,200 published items (S 23.83, S with F's body 42.3). Refuted if either reaches half the gain, C at or above 33.1: if the MLP-only swap does, a patch of MLP neurons has a direct path; if the attention-only swap does, the skill sits mostly in attention, and the patch's restriction to MLP neurons comes back to the coordinator before round 2 with this number. Read: `stage_a.json` `v26.O17_body_split.Y42`, written before data. |

---

## 16. Budget

Rates measured on one L40S, g6e.2xlarge, 2026-11-06. The H100 rates in `RESEARCH_methods.md` do not scale by one factor, so the budget uses each rate directly. Artifacts: `results/bytegraft/smoke/rate/`, `results/look_1/`.

| work | plan at H100 rates | measured on L40S | ratio |
|---|---|---|---|
| gradient step, BF16, 32 rows of 256 bytes | 166 KB/s | 20 KB/s, 19 GB peak | 8.3 |
| gradient step, F32, same rows | 166 KB/s | 8.7 KB/s | 19 |
| forward, F32 | 69 KB/s | 16 KB/s | 4.3 |
| forward, BF16 | 69 KB/s | 45 KB/s | 1.5 |
| `decode`, batch 1, one process | 0.06 s per item | 0.23 s per item, on 12,000 published items and every read of the rehearsal; 0.22 s per item on 1,200 published items on 2026-11-07 (measured: `look2` metrics, `twin_S.s_per_item_decode`) | 3.8 |
| `decode`, batch 1, four processes | | 8.69 items per second in all, against 4.48 with one process (measured: `look2` metrics, `throughput.4.items_per_s_total`, `throughput.1.items_per_s_total`) | |
| `fold`, batch 1 | 0.05 s per document | 0.26 s per document | 5.2 |
| default fit, 2,000 steps | 0.05 GPU-h | about 0.43 GPU-h, computed from the rows above, not yet timed end to end (assumed; measured by the `look2` `fits` job) | 8.6 |

Row length barely changes the gradient rate: 14 to 20 KB/s from 256 to 24,512 bytes per row under BF16. BF16 gradients have cosine 0.998 and norm ratio 0.994 against F32 on the whole body, on the same batch. Scores read F32. An entry costs 0.23 GPU-h for `dev` and `check`, and 0.14 more with guards, plus about 170 s of apply, sync and bookkeeping (assumed; measured by round 1 stage A).

**v2.6 arithmetic.** v2.5's total of 143 assumed `dev` reads by the teacher-forced scorer, which is cancelled (§7). The table starts from v2.4's stages, where `decode` scores everything, and shows every step. All entries are L40S GPU-h, assumed, and measured by each stage's jobs unless a key is named. Units: an entry's `dev` and `check` read is 0.23 GPU-h at one process (the paragraph above); with four scorer processes a `dev`-sized read of 1,200 items is 1,200 / 8.69 = 138 s = 0.038 GPU-h (measured: `look2` metrics, `throughput.4.items_per_s_total`), and an entry's `dev` and `check` read is 3 × 0.038 + 0.047 of apply = 0.162; a default fit is 0.43.

| step | arithmetic | GPU-h | running total |
|---|---|---|---|
| v2.4's stages, `decode` scoring everything | round 0 3 + stage A 35 + stage B 13 + `hnetroom` 5 + round 2 34 + round 3 28 + round 4 21 + round 5 20 | 159 | 159 |
| v2.5's stage A reads, by §16's own rule once the agreement check failed | layer map 1.2 + accuracy with one slice kept 1.4 + O reads 0.2 + neuron map 0.5 | +3.3 | 162.3 |
| v2.5 additions that rule left out | `look2` `--part twin`, done, about 1 (assumed; the job's docstring) + `look2` `fits` (L4 to L6) about 6 (assumed; the job's docstring, measured by that job) + R1, one allotment of 10,800 kernel seconds, 3 + interim W0 read 3 | +13 | 175.3 |
| stage B: v2.5's fits on four selectors and with no Δ dropped (adoption A7) | 10 fits (5 at each of 2 sizes) × (0.43 fit + 0.23 `dev` and `check` + 0.047 apply) | −7.1 | 168.2 |
| four scorer processes: 1.94 times the items per second of one (measured: `look2` metrics, `throughput.4.items_per_s_total` 8.69 against `throughput.1.items_per_s_total` 4.48) | `decode` GPU-h outside the editors' and class `N`'s fixed allotments, at one process: stage A 22.3 (77 entries × 0.23 + `scalar` 120 reads × 400 items × 0.23 s = 3.07 + published `decode` 2 × 12,000 items × 0.23 s = 1.53) + stage B 1.15 (5 entries × 0.23) + round 2 10.58 (46 × 0.23) + reads on `L` parents in rounds 3 to 5, 4 + W0 read 3 + held-out reserve 3 = 44.0; saving 44.0 × (1 − 1/1.94) = 44.0 × 0.485 | −21.3 | 146.9 |
| new reads, four processes, v2.7 as the code at `b217c9cd3` makes them | units: `decode` items / 8.69 per second, plus 0.047 of apply per state read. Before A1: the empty patch 0.29 (one entry, 0.162 for `dev` and `check`, plus its guards, about 1,300 `decode` items and 1,200 `fold` reads at 0.26 s: 0.13), the deciding-row check 0.1 (2,400 forward passes, assumed), S and F on the 1,200 0.08 (2,400 items); stage A, by adoption: A1 0.20 (4,800 items + 1 apply), A17 0.68 (9,600 items + 8 applies: 2 samples, 2 most-changed sets, 2 random sets each unscaled and dosed), A2 0.50 (15,050 items with S's 50 rows cached = 0.48, + 800 backward passes of the candidate screen, about 0.02, assumed), A3 0.17 (2,472 items + 2 applies), A5 0.56 (3,600 items + 3 applies + 0.3 of prefix forwards), A6 0.34 (4,800 items + 4 applies), A13 0.26 (3,600 items + 3 applies), A18 0.01; by opening: O1 0.09, O2 0.26 (4,800 items + 4 applies); realized-change forwards 0.06 (about 7,000 at 40 s per 1,200, assumed); sum 3.6, where v2.6 wrote 2.47; stage B: 8 entries × 0.162 = 1.30 | +4.9 | 151.8 |
| new fits | adoption A4: 2 fits × 0.43 + 3 reads (3,600 items + 3 applies) 0.26 = 1.12; adoption A7's learned mask: 2 × 0.43 = 0.86 | +2.0 | 153.8 |
| per-entry forward for KL at `dev` prompt positions and realized change (adoptions A8, A19) | 157 entries outside the editors (stage A 98 with the empty patch, stage B 13, round 2 46) × 40 s (assumed: 1,200 prompts of about 500 bytes at 16 KB/s) | +1.7 | 155.5 |
| adoptions L1 to L7 | round 3: L5 0.4 + L6 0.1 + L7 0.05 + L2 5 × 0.124 = 1.17; round 4: L4 2 × (0.43 + 0.162) = 1.19 + L2 3 × 0.124 = 1.56; round 5: L2 0.37. L1 and L3 use round 5's editor runs | +3.1 | 158.6 |
| C52 reads, 2026-11-09 | the forced first divergence read about 830 items × 4 passes, about 0.2 (assumed; measured by stage A) + the first-divergence table's `_decide` on the S-wrong `dev` items, about 0.02 (assumed) + the unchanged-entry counts 0 (no forward); the margins and the strict read add no generation | +0.2 | 158.8 |
| C53 and the review's reads, 2026-11-09 | the ieee diagnostic: 50 items × 2 models × (one `decode` + about 2.5 forwards), about 0.01; the forced-parse comparisons: about 2 per forced item × 830 × 2.5 forwards, about 0.1, and F on 50 items, about 0.01 (assumed; measured by stage A) | +0.1 | 158.9 |
| **first set of rounds, v2.7 with C52 and C53** | | | **158.9** |

By stage (assumed; measured by each stage's jobs):

| stage | L40S GPU-h | LLM runs | LLM $ (assumed; measured by each run) | what it holds |
|---|---|---|---|---|
| round 0 and preliminary measurements | 13: about 4 done, 9 to go | 1 short live editor run done; R1 | 0.15 measured; up to 25 | the agreement check and L8 done; `fits` (L4 to L6); R1 |
| round 1, stage A | 33.6 | reader R-A and 2 reader control runs, through the API | 9 to 24 | 77 v2.5 entries and 20 new ones, the empty patch, the deciding-row check, S and F on the 1,200, the forced first divergence read, the first-divergence table, `scalar`, published reads, the opening reads, A4's fits |
| round 1, stage B | 7.7 | reader R-B, through the API | 3 to 8 | 13 entries, 2 learned-mask fits, F′, the gains references |
| `hnetroom` | 5 | 0 | 0 | |
| round 2 | 29.4 | 0 | 0 | 46 entries, 32 fits |
| round 3, with round 2 | 28.2 | 5 editors, reader R-3 | 70 to 100, plus 2 to 5 for adoption L7 | 15 h of editors, 9 h of class `N`, reads, adoptions L2, L5, L6, L7 |
| interim W0 held-out read | 1.6 | 0 | 0 | one read of `sealed_w0` |
| round 4 | 21.8 | 3 editors, reader R-4 | 42 to 65 | 9 h of editors, 9 h of class `N`, reads, adoptions L2, L4 |
| round 5, with the reserve for the held-out read | 18.7 | 3 editors: adoption L3's pair and adoption L1 | 42 to 57 | adoption L2 |
| **first set of rounds** | **158.9** | **11 editors, 4 readers, 2 reader controls, R1** | **193 to 284** | |

2026-11-09: round 2's 29.4 GPU-h is cut to about half, the freed hours kept as a reserve for following up findings; the rows above are not yet recomputed (`JOURNAL.md` 2026-11-09).

The stage rows sum to 158.6 before rounding (v2.6: 157.4; v2.7 adds 1.2 for the three reads before A1 and the random comparisons read unscaled and dosed). The rounds hold 11 editor runs (5, 3 and 3); v2.5 wrote 12. The LLM dollars are v2.5's ranges for the editor and reader rows (11 editor runs at $13.5 to $18.7 each, v2.5's round rows less the reader runs), plus the two reader control runs at $3 to $8 each and L7's generated contexts.

**Where the plan lands against the user's ceilings.**
- Billed instance-hours: 158.6 GPU-h plus LLM thinking time on billed instances, 12 runs (11 editors and R1) × 1.8 to 2.9 hours (assumed; measured by the editor runs) = 21.6 to 34.8, gives 180.2 to 193.4 billed hours, 7 to 20 under the ceiling of 200, about $404 to $433 at $2.24 per hour. With the 10% rerun reserve on top, 198.2 to 212.8: under at the low end, 13 over at the high end. CPU jobs (`r7i`) are outside this count.
- API tokens: $193 to $284 of plan against the user's ceilings of 2026-11-08: a hard ceiling of $600 and a soft ceiling of $400 that the set of rounds finishes under. The plan's high end sits $116 under the soft ceiling. The rule: R1, the readers and their controls are charged first; the measured cost per editor run after round 3 is written in round 3's `PLAN.md`; if it puts the set of rounds over $400, round 5 runs 2 editors in place of 3 (adoption L3's pair stays, adoption L1 moves to the next set of rounds). Nothing is planned above $600. Every token spent is high leverage: no run, read or reader is launched without the question it answers written first (the user, 2026-11-08: "Every single token we use has to be high leverage and should not be wasted").

Here f is 1.5 for every clock in this file (assumed; measured by round 1 stage A's `rates`): an editor run holds 10,800 kernel seconds, a `dev` read of 1,200 items takes 267 s on one process (measured: 1,200 × 0.2226 s, `look2` metrics, `twin_S.s_per_item_decode`) and 138 s with four processes (`throughput.4.items_per_s_total`), and a default fit about 1,560 s (assumed; measured by the `look2` `fits` job). Four scorer processes ran in `look2`'s throughput read; their use in the round jobs is assumed above and measured by stage A's `rates`. Round 1 sets its worker count at the start of each stage's reads, with S, F and the working model loaded: workers = min(3, ⌊(free GPU GB − 4) / 6.5⌋, ⌊(free host GB − 8) / 6.5⌋), at least 1, so the job and 1 to 3 workers, recorded with both free-memory numbers in `stage_a.json` and `stage_b.json` under `readers`; O leaves the GPU and host memory after the O reads, and `o_reads` says so (C48). The round-1 job at `b217c9cd3` runs one scorer process, so stage A's 58,322 `decode` items of the opening reads would take about 3.6 h of wall clock (0.22 s per item) against 1.9 h; four processes in round 1 are being added (§8, "Stage A as the code runs it", row 13). One lever is left if a round runs long: fewer `check` reads on the curve of accuracy against Δ kept, which would save about 6 (assumed; measured by round 1 stage A). `scalar` already reads 400 `dev` items in place of 1,200, which saved 6. If the fixed teacher-forced scorer passes a rerun of the agreement check, its own speedup over `decode` (1.6 to 1.8 in the broken run, opening O7) would come on top. Round 1 stage A's `rates` replace these numbers.

Keep 10% of billed hours as a rerun reserve. **Ceiling for the first set of rounds: 200 billed instance-hours (confirmed 2026-11-05) and, for API tokens, a hard ceiling of $600 with a soft ceiling of $400 that the plan finishes under (the user, 2026-11-08, replacing the $225 of 2026-11-05).** The user's caveat: whatever can run on the L40S allocated runs there, since AWS credits cover it, and a higher or bigger GPU is used only where it is most efficient. The user reports three API keys holding $600, with $200 more after the reset. `keys.env` holds two Anthropic keys, both of which answered Opus 5.5 on 2026-11-05, and one DeepInfra key. The reserve for the held-out read is set aside first. It is computed after J0b at measured rates, and any excess over 3 is written in round 3's `PLAN.md`, with what it cuts. Key 2's status is unconfirmed.

### 16.1 NEW and REUSED

| item | status |
|---|---|
| `pg`, `run_job.sh`, `hf_online_setup` (`diff_harvest.py:36-52`) | REUSED, `run_job.sh:79` CHANGED |
| `seed_weights_cpu.sh`, `_build_pin_venv`, `analyze.py` `PRICES` | CHANGED, §13.1, §9.4 |
| OLMES fork | REUSED, pinned |
| `infra/pg/bytegraft_models.py`: load, apply, hash | NEW |
| `infra/pg/bytegraft_score.py`: `decode`, `decode_strict`, `token_decode`, `fold`, `ffold`, `joint` | NEW |
| `infra/pg/bytegraft_items.py`: fresh sets | NEW |
| `infra/pg/bytegraft_fit.py`: default coherence step | NEW |
| `infra/pg/bytegraft_lib.py`: helper library | NEW |
| `infra/pg/bytegraft_board.py`: entries, classes, results table, promotion, lessons validator | NEW |
| `infra/pg/bytegraft_loop.py`, `_scorer.py`: editor loop, `check`, `commit` | NEW |
| `infra/aws_pg/jobs/bytegraft_*.py`, `bytegraft_dryrun.py` | NEW |

### 16.2 References

Bolmo: Minixhofer et al., Nature 658, 915–922 (2026); arXiv 2512.15586. H-Net 2507.07955. ReasonMaxxer 2605.06241. LoTA 2406.16797. LT-SFT 2110.07560. SpIEL 2401.16405. Diff Pruning, Guo, Rush, Kim, 2012.07463. DARE 2311.03099. TSV 2412.00081. DG-Hard 2605.20296. Prompt distillation, Kujanpää et al., 2412.14964. Keep-if-better bias 2610.09239. Ladder 1502.04585. Weight-Space Programming post, 2 Nov 2026.
Read levels and queries are in `RESEARCH_methods.md`, `RESEARCH_repair.md`, `LIT_surgery.md` and `LIT_bytes.md`.
