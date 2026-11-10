# BYTEGRAFT handoff, 2026-11-07, updated 2026-11-08 for SPEC v2.7, 2026-11-09 before the rehearsal, and 2026-11-10 (§0)

Read `MISSION.md` first. Its words table governs this file.

## 0. Start here (2026-11-10)

No round has run. Everything below is exploratory: smoke item-set folders, the throwaway seed, never a claim. `MISSION.md` first.
§0 as it stood on 2026-11-09 is §13 (history). The runs, scripts and launch commands are in `JOURNAL.md` and `scripts/`.

**(a) What we know.** Items: the 1,200 published items unless the row names `dev` (smoke_7's 1,200, or 96 in the rehearsal) or `check`
(smoke_7's 2,400, S 14.42). Rehearsal files are under `s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/`.

| what | reading | file, key |
|---|---|---|
| S and F | S 23.83, F 54.33 | look2 `metrics.json` (`s3://…/results/bytegraft/look2/1/twin/out/`) `steps.twin_S`, `steps.twin_F` `.C_decode.C` |
| body swap split, log-odds of the gold byte at S's first wrong byte, 317 F-right items | attention +0.06 (−0.09 to 0.24), MLP +1.81 (1.56 to 2.07), whole +3.00 (2.71 to 3.29), interaction +1.13 (0.87 to 1.38); on accuracy 21.50, 29.00, 42.33 | `results/body_split_logodds/body_split_logodds.json`, subset "F right"; rehearsal `rounds/R1/stage_a.json` `v26.O17_body_split` |
| DARE sample, 1% of Δ's MLP entries × 100 | C 0.00, below S | `stage_a.json` `v26.A17_dare.dare_0.01.C` |
| half the weight change | 31.5, 7.67 of 30.50 points; not read on log-odds | look2 `steps.twin_alpha_0.5.C_decode.C`; rehearsal `board.jsonl` `R1.alpha.*` |
| layer map, 96 `dev` items | single layers −5.2 to +3.1; the last k layers negative through k = 9, +13.5 at k = 16 | `smoke/rehearsal_2/board/layer_map.json` |
| copies of the top of Δ, no fit, 10⁵ and 10⁶ numbers, 96 items | no gain on `check` for any selector | `board.jsonl` `R1.keep.{norm,svd,grad,random}.*` `G_check` |
| editor runs, smoke_7 `dev` | `r1_pre_1` passed, $0.227; `explore_pre_1` (goal v3) 21.75 at 9,830,387; `explore_pre_2` (goal v4, item-led; 792 neurons, 5 heads) 27.08 at 8,537,341; `matched_1` (gradient ranking, same size and fit tokens, no LLM; 1,389 neurons, 170 shared) 28.25 at 8,534,014 | `results/bytegraft/{r1/r1_pre_1,explore/*}/out/` `result.json`, `manifest.jsonl` |
| the same on `check` | `explore_pre_2` 25.54, `matched_1` 26.29; editor minus matched −0.75 (−2.71 to 1.21) | `results/explore_pre_2/check_gain.json` |
| neuron arms at 8.5M and no F, `check` | random neurons at F's values (`m8m_random_1`, 1,389) 20.29 (+5.88, 4.71 to 7.08), minus `matched_1` −6.00 (−8.04 to −3.92); the same neurons at S's values fitted to gold bytes, F never loaded (`m8m_random_ce_1`), 22.04 (+7.62, 6.42 to 8.88), 64% of `matched_1`'s +11.88 | `results/arms_1m/arms_1m.json` `runs.m8m_*`, `m8m_random_1_minus_*` |
| scripted arms at about 10⁶, `check` | gradient ranking 22.12 (+7.71 over S, 6.33 to 9.04; at rate 1e-4 24.04), random neurons 18.08 (+3.67), low rank from Δ's top components at rate 1e-5 17.42 (+3.00); ranking minus random +4.04 (2.79 to 5.29) | `arms_1m.json` from `explore/m1m_*_1/out/` |
| LoRA in PEFT's form, rank 1 on all 112 body matrices, α 32, `check` | rate 1e-4: 753,664 numbers, 32.04 (+17.62, 15.92 to 19.33); minus the ranking at 1e-5 +9.92, at 1e-4 +8.00 (6.46 to 9.54); minus `matched_1` +5.75, the editor's patch +6.50 (4.83 to 8.21). Rate 3e-4: 32.88, +0.83 over 1e-4 (−0.62 to 2.25) | `arms_1m.json` `runs.m1m_lora_lr*`, `m1m_lora_lr1e-4_1_minus_*` |
| component map of the LoRA patch P0 (`components_1`), log-odds at S's first wrong byte, 413 `dev` items | gain 2.185; removing the MLP terms loses 75%, the attention terms 42% (0.31 of it in layer 0); largest single terms layer 8 gate 0.122, layer 0 k 0.118, layer 0 v 0.106; the 112 single drops sum to 111% of the gain, 13 negative; top 32 kept, 480 `dev` items: 22.92 unfitted, 28.33 refitted (all 112 34.79, S 15.21); `guard_proxy` S 17.00, P0 17.50, top-32 refit 17.75 | `results/components_1/components_1.txt` from `explore/components_1/out/components.json` |
| token-level model O | O 22.0, O with F's whole body 26.0: sub_word 15 to 51, ins_word 8 to 34, del_word 8 to 30, swap_word 1 to 15, spell 51 to 33 | look2 `steps.L8` |
| stored patches on O, `token_decode` | editor (`explore_pre_2` commit 3) 33.92, +11.92 (9.50 to 14.25), 206 gained, 63 lost; ranking (`matched_1`) 31.42, 243 / 130; ranking minus editor −2.50 (−5.00 to 0.08) | `o_transfer/o_transfer_1/out/metrics.json` `steps.<state>`, `steps.compare` |
| controls on O (`o_transfer_3`) | F's values on the editor's support, no fit, 16.42, on the ranking's 17.92; editor's patch × 0.5 28.25, × 1.5 25.58; F − S best 28.75 (λ 0.7, 0.8), λ 0.8 minus editor −5.17 (−7.92 to −2.42) | `o_transfer/o_transfer_3/out/metrics.json` `steps.<state>`, `steps.compare` |
| the 10⁶ arms on O (`o_transfer_4`) | LoRA 33.67, +11.67 (8.83 to 14.58), 254 / 114, 208 eos stops; LoRA minus the editor's patch −0.25 (−2.83 to 2.42); gradient ranking 28.17, random neurons 24.33, low rank from Δ 23.67 | `o_transfer/o_transfer_4/out/metrics.json` `steps.<state>`, `steps.compare` |
| rehearsal and GPU tests | `r1a_4`, `r1b_1`, `r2_2` exit 0 in 27,911, 15,553 and 4,139 s; `gpu_smoke/6` 9 of 10 selected passed (`fit_terms` fixed in `789ef58e5`); `gpu_smoke/7` exit 0, 5 of 5: `term_effect` gap 0.0 and 0.62 s a call, `term_reads` 0.44 s, `qk_recipe` dose ratio 1.96 at twice the gain, `fit_terms` | each prefix's `out/metrics.json` `elapsed_s`, `counts`, `tests.<name>.summary`; STATUS |

**Size frontier on `check`** (S 14.42; `arms_1m.json` `runs.<run>.C`; the 8.5M row `results/explore_pre_2/check_gain.json`):

| N | patch | `check` |
|---|---|---|
| 262,144 | LoRA rank 1, attention matrices only (`m1m_lora_attn_1`) | 21.62 |
| 278,528 | top 32 of P0's terms, refitted with 1.5M tokens (`components_1`) | 29.00 |
| 376,832 | LoRA rank 1, layers 8 to 15 only (`m1m_lora_l8_15_1`) | 29.50 |
| 491,520 | LoRA rank 1, MLP matrices only (`m1m_lora_mlp_1`) | 25.67 |
| 753,664 | LoRA rank 1, all 112 matrices, rate 1e-4 / 3e-4 (`m1m_lora_lr*`) | 32.04 / 32.88 |
| 995,328 | gradient ranking, 162 neurons, rate 1e-4 (`m1m_grad_lr1e-4_1`; at 1e-5 22.12) | 24.04 |
| 8,534,014 / 8,537,341 | gradient ranking (`matched_1`) / the editor's patch (`explore_pre_2`) | 26.29 / 25.54 |

Readings. The interaction is real, about 38% of the whole-body effect; attention gives nothing alone and pays only with the MLP
change; accuracy, a threshold, overstated it. The DARE sample breaks the model. S's body equals O's by hash on all 176 tensors (J0a,
`results/smoke_ids_1/`), so a body-only patch for S applies to O as it is. At 10⁶ numbers the form of the change decided more than the
choice of units. Within whole neurons a chosen support gains about twice a random one at both sizes; a patch that never saw F gains
64% of the ranking's gain at 8.5M. In LoRA's form the gain is close to additive over terms, mostly MLP, with attention mattering in
layer 0, and pruning needs a refit; layers 8 to 15 and the refitted top 32 keep 86% and 83% of the full LoRA's gain with 50% and 37%
of its numbers.

**(b) What is running** (checked 13:07Z, 2026-11-10: `aws ec2 describe-instances`, each prefix's `heartbeat.jsonl` and STATUS).

| prefix under `results/bytegraft/` | instance | state |
|---|---|---|
| `explore/explore_pre_3`: LLM editor pre-flight from S, goal text v6, rank-1 tools, key 1, caps $6, 50 turns, 5,400 s, at `f8ed272b6` | g6e.2xlarge `i-0db2d73a332667bfa` | heartbeat 13:06Z, no STATUS |
| `explore/components_2`: P0 refitted, two random 32 matched on N, 1.5M tokens each, C outside the ranking items | g6e.2xlarge `i-045ad844a5bb8d158`, up 13:04Z | heartbeat 13:07Z, no STATUS |
| `explore/m1m_lora_lr3e-5_1`: LoRA at rate 3e-5 | g6e.2xlarge `i-0055496f54108dc77`, up 12:19Z | running, but the last heartbeat is 12:39:34Z; no STATUS. Not diagnosed |
| `o_transfer/o_transfer_5`: `m8m_random_ce`, `m8m_random`, LoRA 3e-4, layers 8 to 15 and `matched_1` on O | none | launcher retrying: g6e.4xlarge over the 32-vCPU quota |
| `gpu_smoke/7` | ended | STATUS `exit=0`, last heartbeat 13:01Z ((a), GPU tests row) |

Built, not run: `launch_editor.sh compress` and `refit`, goal text v7 (`f8ed272b6`). Not built: O29's controls (2) and (5).

**(c) Next, in order.**
1. Read `explore_pre_3`: its conversation, `tool_use.jsonl` and first commit, before any full-length editor run.
2. `gpu_smoke/7` gated the term reads and passed: the review's condition for giving `term_effect` and `term_reads` to an editor (G2, G3) is met.
3. `compress_pre_1`: the editor from P0 at the top-32 refit's size, bar 29.00 on `check` at 278,528. Commands: the header of
   `scripts/launch_editor.sh`, mode `compress` (the cap is read from `components_1`'s `result.json`; the beat is built by
   `beat_from_run.py --curve` into `results/components_1/beat.json`). After it, the matched-tokens refit (mode `refit`, BG_SETS
   top32,random32:0,random32:1, BG_FITS the editor run's own `fit_terms` calls).
4. Read `components_2`, then `o_transfer_5` and `m1m_lora_lr3e-5_1`.
5. One fp32 LoRA run at the best rate (`BG_FP32=1`).
6. Before the tag `bytegraft-freeze-1`: W1's wording and comparison set (LoRA in the field's form is the gradient comparison; the refitted
   pruning curve is the comparison for the editor's compression) and the editor's units, written into `PREREG_1.md`; the trimmed stage A;
   then the tag, the real-seed build, stage A on g6e.4xlarge, reader R-A (`--count-only` first, `--max-dollars`).

**(d) Launch rules learned on 2026-11-09/10**, each also in §8 with the run that taught it: a capped pre-flight, read, before any
full-length editor run; the goal text is reviewed like code; a gain is the method's only after a scripted arm at equal size, items and
fit tokens; interaction and location on a continuous readout; g6e.4xlarge first for a job that loads S, F and O; a file passed to a job
is on S3 or under a path `pg.py` ships; a known-answer test not solvable by subtracting the weight files; a launch worktree keeps its
checkout while a launcher retries from it; a new launch worktree needs the `.pgvenv` link, and a launch log is read after its first
attempt; the editor's tool trains in the same form as the comparison it is asked to beat.

**(e) The ideas steering the next runs (2026-11-10).** Detail, tests and status in `openings_2026-11-10.md`.
1. *A patch is also scored on the token-level model O* (O25, O29). Fitted patches raise O roughly in step with their gain on S; S's
   interface was trained to copy O's (Bolmo §3.2.1), so transfer alone cannot tell mechanism from fit. O29's controls (3), (4): `o_transfer_5`.
2. *The editor's unit is the rank-1 component* σ·u·vᵀ (O22): 4,096 numbers on a 2048×2048 projection; it adds (v·x)·u, v says when it
   acts, u what it writes. Published as an interpretation (Cai et al. 2510.00553 App. E; Steer2Edit 2602.09870). Test: `explore_pre_3`.
3. *At small size the comparisons are LoRA, a random support and the refitted pruning curve* (O23, O30). LoRA beats every neuron arm
   and the editor's 8.5M patch on `check`; by `SPEC.md` §2.3's row R-LLM the editor's job moves to reading and compressing the LoRA
   patch: `compress_pre_1` against the top-32 refit.
4. *Build order* (O20, O31): on log-odds F's attention alone gives +0.06 and MLP alone +1.81; in the LoRA map the MLP terms carry 75%
   of the gain and the attention terms 42%, a third of that in layer 0.
5. *Where this study is hard*: the sample breaks the model, no single layer carries the gain, the interaction is real. Very small trained
   comparisons are published for RL pairs (Cai et al.; TinyLoRA), which an RL pair as the second skill would face (X6).
Caution, with its refuter (O28): an agent may write a routing change where a gradient fit has little signal; against it, the fit has F
as a target at every position, so it may have no plateau.

## 1. Where the work is

| what | where |
|---|---|
| worktree | `/Users/abaybektursun/projects/interp_research-bytegraft`. Work here, never in the main worktree |
| branch | `research/bytegraft`, pushed to `origin` (github.com:abaybektursun/borrowed-geometry) |
| program folder | `studies/bytegraft/` |
| the authority | `SPEC.md`, DRAFT v2.7, not pre-registered. `RESEARCH_methods.md` "First five rounds" is adopted by reference; SPEC wins on conflicts |
| build plan and interfaces | `ENGINEERING.md` |
| milestone record | `JOURNAL.md` |
| ideas, newest on top | `IDEAS.md` (171 ideas on 2026-11-07; adoptions L1 to L7 added on top on 2026-11-08). Any new idea for grafting or connecting networks goes on top |
| build notes | `NOTES_core.md`, `NOTES_harness.md`, `NOTES_arms.md` (§6 lists what only a cloud run settles) |
| code | `infra/pg/bytegraft_*.py`, `infra/aws_pg/jobs/bytegraft_*.py`, `infra/aws_pg/bg_launch.sh` |
| launch scripts | `studies/bytegraft/scripts/rehearse.sh`, `launch_editor.sh`, `make_smoke_bank.py` |

Read in this order: this file, `SPEC.md` §0 to §2 and §7 to §9 and §16, `JOURNAL.md`, `NOTES_arms.md` §3 and §6, then the code you touch. The project `CLAUDE.md` tells you to read `studies/vla-trace/README.md` before research work. That line is about a different program, so for BYTEGRAFT start here.

## 2. The user's decisions, in their words

These are binding on the spec, the editor prompt, notes and reports.

- Goal (2026-11-05): the smallest weight patch that gives a model a skill it lacks, written by an LLM editor with every tool. "LLM-based weight space programming is extremely new, so we will have to innovate here."
- "We're not really banning anything. We just want high leverage and what will truly work the best. It's just we need to be weight space programming oriented, because that is the most novel and most promising direction right now that we need to exploit as much as possible while it's new."
- "do not just set up yourself for not to lose, but play to actually win ... we'll have to iterate on multiple ideas, and the weight space programming will most likely not work in the beginning. So we have to set up the project in a way where we can iterate and combine different ideas."
- Mindset: positive, problem-solving, optimistic, explorative. "Learn from everything. Everything is a lesson! Let every experiment and result teach us and guide us. But NEVER introduce 'not possible' attitude." "If it didn't work we figure out why and try until it works!" Results read "not yet, at this size, budget and methods", never "not possible".
- "must capture all the experiment data so we can analyze deep"
- Any idea found by accident for grafting, transplanting or connecting networks, subnetworks or skills goes on top of `IDEAS.md`.
- Compute (2026-11-05): ceiling for the first set of rounds approved, 200 billed instance-hours and $225 of tokens, "Whatever can be run on the L40S allocated there ... And only what is most efficient on higher and or bigger GPUs allocate them." Setup, commits, worktrees and repos: "assume you have God mode".
- Tokens (2026-11-08), replacing the $225 of 2026-11-05: "API tokens -> Ceiling is $600. But Soft ceiling is 400. We should hopefully finish by 400. Every single token we use has to be high leverage and should not be wasted."
- API keys: "3 different API keys totaling $600", and $200 more after the reset. The third key is coming (§10).
- **No limits (2026-11-06):** "Setting limits is a lazy and bad design choice. It's significantly better to have no limits, but instead interval checks that make sure the jobs are healthy and working properly." This is why step 1 exists.
- 2026-11-07: "The next agent will go ahead and start executing the research."
- **The words that bind (2026-11-08)**, verbatim from `MISSION.md`:
  - "I realized Opus and Claude models are really good at squashing scientific imprecision. But often it also squashes rare opportunities and misses great opportunities. Let's make sure in this research we do not do that. We always have to be open and always make sure that we seek out opportunities and are always in a problem-solving mindset. Every single thing is a lesson to be learned for the next thing."
  - "Success means, if there is any tiny opportunity, finding it. Success means following our curiosity and interestingness and stumbling upon gems that we did or did not expect. Success means not having any bugs and wrong assumptions. Success means not getting stuck in the weeds and getting lost in language and terms."
- **The Fable rule (2026-11-08):** "Fable tokens are spent only on high-leverage work: briefs, review, decisions. Code, launches, watching jobs and journaling go to Opus subagents, at most two at once."
- **2026-11-09:** "No there are no decisions that are mine. You are working autonomously."

  The coordinator's decisions taken on that word, 2026-11-09:
  - The go for GPU work is taken: the rehearsal launches after C51 and its review.
  - Decision D2: the editor stays an API agent with a kernel on the instance (built; sandbox check 20 of 20 at `results/bytegraft/smoke/sandbox/3`; live run 9 turns, $0.147, at `results/bytegraft/smoke/t3/llm_1`).
  - Decision D1: two editor runs on Fable 5.1, paired against the Opus repeat pair of round 3 at the same angle, P0 and allotment; the model id taken from the API's model list at launch; the cost written in round 3's PLAN.md before they run.
- **2026-11-09:** "Good, I agree. Please apply your changes. Let's not get stuck in the weeds. We just want to make sure as we do longer or bigger runs (in terms of time and API money spend) we are not running anything malformed and we will not waste money or time - Precious resources."
- **2026-11-09:** "Less context, less text, more misson, more real work"
- **2026-11-10 UTC:** "Think more Abstractly and creatively. Be amazed and awe-inspired by these ideas. Explore the possibilities."
- **2026-11-10 UTC:** "Update our research documents, most relevant ones. Set us up for success." This is the coordinator's reading of the dictated message, which reads "Great update. Our research documents, most relevant ones Set us up for success."

## 3. Standing rules, from CLAUDE.md and the user

- Commit named files only, never `git add -A` or `git add .`. Simplest code. No try/except that hides an error. Fail loud.
- Never type an LLM model name from memory; verify it. The editor uses `claude-opus-5-5`, effort `high`, checked live on 2026-11-06.
- Two words are banned in all output by the user's order; in their place say "cancelled" or "does not count", and "record" or "log". Name the measure (accuracy on the twelve tasks, loss on ordinary text), never a vague word for harm or quality.
- Subagents: `model: "opus"` on every Agent call, never Fable workers. The staged rules drop the two-agents-at-once limit; until the user approves staging, the live rule still says two at most.
- No claude.ai Artifact features. Deliver pages and images as local files.
- Persistent context (CLAUDE.md, `.claude/`, memory) is read-only. Write changes to `~/.claude/context-staging/` at the same path.
- The laptop is a control plane: no models, weights or log polling there. AWS profile `fuelos`, region `us-east-1`, on every call. Fresh S3 prefix per attempt. Poll `metrics.json` and `STATUS`.
- Do not touch other sessions' instances. `pg ps` shows them, named `pg-pipeline`.
- Estimates in GPU-hours. A number without an artifact does not exist.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## 4. What exists and works

| piece | state | artifact |
|---|---|---|
| models | S `allenai/Bolmo-1B-Stage1` `c5ac3c1b`, F `allenai/Bolmo-1B` `452690a8`, O `allenai/OLMo-2-0425-1B` `a1847dff`, tokenizer `allenai/dolma2-tokenizer` `5292e5d6`, seeded to `s3://pg-lineage-769063704696/weights/hf/hub/` | `SPEC.md` §3.1 |
| venv | `s3://pg-lineage-769063704696/bake/bytegraft-venv-v2.tgz`, 4.34 GB, torch 2.8.0 cu128, transformers 4.57.3, xlstm 2.0.5, mlstm-kernels 2.0.2, OLMES `b501f111` plus the 8 packages its task registry imports. Jobs enter it through `bytegraft_venv.ensure()` | `results/bytegraft/bake/v2_2/` |
| identity | S's body equals O's by hash on 176 tensors. ‖Δ‖ = 522.29 | `results/smoke_ids_1/` |
| env smoke | decode, G-IDENT `BITWISE`, G-APPLY at 1 and 8 threads, G-GRAD, `joint` | `results/smoke_env_1/` |
| sandbox J0c | 20 of 20 probes, sandbox mode `userns`, GPU on, no network, no IMDS | `results/bytegraft/smoke/sandbox/3` |
| editor, scripted | 10 turns, 1 `check`, 1 `commit`, replay and the Ladder mechanism through `result.json` | `results/bytegraft/smoke/t3/script_3` |
| editor, live Opus | 9 turns, $0.147 on key 1, thinking and cache work, turns 1.3 to 13 s. Never committed: one fit used the last 941 s of its 1,200 s | `results/bytegraft/smoke/t3/llm_1` |
| item-set build (job `bytegraft_season`) | passes with the throwaway seed `/pg-lineage/bytegraft/season-seed-smoke`. Pool 25,795 words, 292,517 sentences. OLMES documents: CUTE 14,000, ARC 3,548, MMLU 14,042, HellaSwag 10,042, Lambada 5,153 | `results/bytegraft/smoke/season_build/7`, item-set folder `results/bytegraft/bank/smoke_7/season_1/` |
| miniature item-set folder | 8 items per task cut from `smoke_7`, for rehearsals | `results/bytegraft/bank/mini_7/season_1/`, held-out sets `s3://pg-bytegraft-sealed-769063704696/mini_7/season_1/` |
| rehearsal | round 1 stage A on real models, 47 results-table entries, killed twice by the time budget while healthy | `results/bytegraft/smoke/rehearsal_1/` |
| dry runs | core 495 checks, harness 30 scenarios, arms 1,586 checks, all pass on `b217c9cd3`; the `twin` and `fits` parts of `bytegraft_look2` on the fake core | §9 |
| the renewal | `sleep` ended 20 min after its last progress, `compute` ran 25 min past a 10-min budget to `exit=0`, `killloop` ended at its last renewal 17.8 min after the kill | `results/bytegraft/lease/1/`, `JOURNAL.md` 2026-11-07 |

## 5. Measured numbers

All exploratory. None is a result.

| read | number | artifact |
|---|---|---|
| first measurements, `decode`, 60 published items per task | word tasks S 18.7, F 77.7, O 18.3; character tasks S 29.3, F 38.8, O 26.0. S and O copy the sentence; F performs the edit | `results/look_1/` |
| skill is a procedure | F spells words just inside and just outside its training list equally, 68.0 and 68.0 | `results/look_1/` |
| bits per byte | S 1.25, F 1.05 | `results/look_1/` |
| published CUTE through OLMES, rehearsal | `fold` F 58.05, S 25.76 against 57.2 and 26.2 published. OLMES and our reader agree on 100% of items | `rehearsal_1/r1a_3/out/metrics.json` |
| gradient rate, BF16, 32 rows of 256 bytes | 20 KB/s, 19 GB peak. F32: 8.7 KB/s. BF16 gradient cosine 0.998 with F32 on the whole body | `results/bytegraft/smoke/rate/3` |
| `decode` | 0.23 s per item, batch 1 | rehearsal |
| `fold` | 0.26 s per document | rehearsal |
| forced-parse read | 48,384 items, 4,740 s | rehearsal |
| estimate for the first set of rounds | v2.7: about 158.6 L40S GPU-h, 180.2 to 193.4 billed hours, about $404 to $433 of GPU, $193 to $284 of tokens (assumed) | `SPEC.md` §16 |

Lesson already in the spec: the gain is mostly a text-editing skill. The editor's goal text now says so (`GOAL_V1` in `infra/pg/bytegraft_loop.py`, sha in `metrics.json` of each run).

## 6. What has not happened

- No pre-registration tag exists. `bytegraft-freeze-1` comes after the preliminary measurements.
- Step 1 is done (`4549da086`). The `twin` part of `bytegraft_look2` ran on 2026-11-07 (§0). Still to run: `fits` with `decode` (`scripts/launch_look2.sh 1 fits`), R1 (`scripts/launch_r1.sh`), and step 2's rehearsal.
- The real seed for the item sets, `/pg-lineage/bytegraft/season-seed`, has never been read. No `bank/season_1/`, no `check` and no `sealed` for the first set of rounds.
- L4, L5 and L6 have no job yet. `bytegraft_look.py` runs L1 to L3, R5 and R10 only.
- The default fit has not been timed end to end. 1,560 s is computed from the rate table.
- Round 1 stage B, round 2, `continue`, the `reads` modes, `hnetroom` and `seal` have run only in the laptop dry run, not on real models.

## 7. Next steps, in order

**v2.7, 2026-11-08.** §0 holds the current order and the step list; stage A opens with the empty patch, the deciding-row check and S and F on the 1,200 before A1 (`SPEC.md` §8).

**v2.6, 2026-11-08.** §0 holds the current order: the rehearsal, `look2` `fits` and R1 pending; then pre-registration 1, the item-set build, and round 1 stage A under v2.6 with adoption A1 first, each round opened by a research pass (`SPEC.md` §5.1). Instruments without a known-answer check (`instruments_2026-11-08.md` §6, and the new v2.6 reads) give no number until one exists (`SPEC.md` §8).

**v2.5, 2026-11-07.** `review_2026-11-07_lenses.md` and `SPEC.md` v2.5 (§1.1 C19 to C25) revise the order below. Step 1 stands, with one correction: network counters alone are not progress, since the streamer's own uploads move them every 30 s (`review` F10). Step 2 stands. Step 3 becomes: the preliminary-measurement job L4 to L8 with the agreement check, the known-answer run R1, pre-registration 1, the item-set build, the neuron map, stage A with the layer map and accuracy with one slice kept, reader run R-A, stage B, R-B, the tag `bytegraft-nonllm-1`, round 3 editors on one instance with round 2 on another, R-3, the interim W0 read, then rounds 4 and 5.

### Step 1. The renewal: no fixed budget, health checks at intervals

**Done 2026-11-07, commit `4549da086`, tested (`JOURNAL.md`).** `pg run` sets the scheduled stop at launch + 25 min and `run_job.sh` moves it to now + 20 min every 5 min on progress; `--no-lease` keeps the old deadline. The text below is the plan as written before the build.

Today every job has a fixed limit, in four places:

| place | what kills the job |
|---|---|
| `infra/aws_pg/run_job.sh:275` | `timeout --signal=KILL "${BUDGET}s"` around the job |
| `infra/aws_pg/pg.py:161` `_arm_deadline` | an EventBridge one-shot schedule `pg-reap-<instance id>` terminates the instance at budget + grace |
| `infra/aws_pg/jobs/bytegraft_editor.py:146, :218` | the editor's own deadline from `--budget-min` less `--stop-margin-min` |
| `infra/aws_pg/jobs/bytegraft_continue.py:64` | the same for class `N` continuations |

The target is no fixed budget, with these parts:

1. `run_job.sh` runs the job without `timeout`.
2. A renewal loop in `run_job.sh` runs every 5 minutes. It reads the newest heartbeat samples, which `heartbeat()` already writes every 30 s, and `out/dmon.log` for GPU use.
3. If any of `cpu_seconds`, `net_rx_bytes`, `net_tx_bytes`, `read_bytes`, `write_bytes` or GPU use moved, it pushes `pg-reap-<id>` to now + 20 minutes with `aws scheduler update-schedule`.
4. After 3 checks in a row with nothing moving, it stops renewing, and the schedule terminates the instance.

Progress in a window, v2.5: CPU seconds of any Python in the job's tree moved; GPU use above 0 in any `dmon` sample; a file under `out/` other than `dmon.log` changed; or `net_rx_bytes` grew by at least 1 MB, a download. Network alone is not progress, because the streamer's own uploads move the counters every 30 s. The loop touches `out/loop_alive` on every request and stream event, so an editor waiting on Opus counts. `pg.py:410` `classify_heartbeats` keeps its two-sample rule for `pg kill`'s guard.

- The instance roles `pg-instance-role`, `pg-bytegraft-editor-role` and `pg-bytegraft-seal-role` need `scheduler:GetSchedule` and `scheduler:UpdateSchedule` on `pg-reap-*`, plus `iam:PassRole` on `pg-scheduler-role`. Write them as policy files under `infra/aws_pg/iam/` and check them with the IAM policy simulator, as was done for the bytegraft roles.
- `pg watch` reads a fixed `deadline_utc` (`pg.py:289`). It must read the schedule's current time instead.
- Failing inputs, each a test on a cheap instance:
  - A job that sleeps forever is terminated within 25 minutes.
  - A job that computes past twice the old budget keeps running.
  - If the renewal loop itself is killed, the instance still ends at the last renewal plus 20 minutes.
- Then drop `--budget-min` from the editor and continue jobs, and update the `aws-pg` skill through staging.
- Open decision for the user, before pre-registration 1: should the editor's 55-minute cell kill (`infra/pg/bytegraft_kernel.py:39`) and its wall deadline also become health checks? Recommendation: yes. The kernel-seconds, turns, dollars and 3-`check` allotments are different. They are the measured resource that every arm gets in equal amount, so the scoreboard compares like with like. Ask the user whether the no-limits rule covers them. **Taken as the working rule on 2026-11-07** (`JOURNAL.md`): allotments stay, cell cap and wall deadline become health checks, until the user says otherwise.

### Step 2. Finish the rehearsal on real models

```bash
cd /Users/abaybektursun/projects/interp_research-bytegraft
bash studies/bytegraft/scripts/rehearse.sh <a log folder outside the repo> r1a_5 r1b_1 r2_1
```

- The results table resumes from `results/bytegraft/smoke/rehearsal_1/board/`, where `rounds/R1/published_reads.json` is already seeded.
- Stage A still has the forced-parse read (4,740 s), the curve of accuracy against Δ kept, and SVD to go.
- Then run `continue`, `reads` in the modes run, rescore, chain, value, closing, references, mount and deep, then `seal` on the miniature held-out set. Use the same order and arguments as `infra/aws_pg/jobs/bytegraft_dryrun_arms.py` lines 262 to 490.
- Every first contact with real data has found bugs so far, listed in §8. Expect more and fix them the same way.

### Step 3. The research, by `SPEC.md` §8 and §13

1. **Preliminary measurements L4 to L6** (SPEC §8 table): F′ curve at 0.1M, 1M, 5M and 17M tokens; the 5M fit restricted to body, decoder plus head, and encoder; one masked fit on top-gradient support at 10⁴ to 10⁷. Build them as a job like `bytegraft_look.py`, on published and training-list words only. Then run one live editor test on throwaway words: `scripts/launch_editor.sh`, with real `--t-dev 280` and `--t-fit` set from the timed fit.
2. **Pre-registration 1**: tag `bytegraft-freeze-1` with these pins:
   - TinyStories `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`;
   - the D_o shard (the smoke used `data/common_crawl-science_math_and_technology-0013/shard_00000006.jsonl.zst`, which is a choice, not a decision);
   - the ARC, MMLU and HellaSwag shas in `bank/manifest.json`;
   - the sha256 of `RESEARCH_methods.md`.
3. **Item-set build for the first set of rounds, with the real seed**, on the profile `pg-bytegraft-seal-profile`:
   ```bash
   ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_season --type r7i.2xlarge --profile pg-bytegraft-seal-profile \
     --weights models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/season_build/1/1 --json --detach \
     --args " --out /work/out --season 1 --sources-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/sources/ \
       --bank-target s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/ \
       --sealed-target s3://pg-bytegraft-sealed-769063704696/season_1/ \
       --stories-revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 \
       --d-o-file data/common_crawl-history_and_geography-0017/shard_00000029.jsonl.zst \
       --dataset-pins arc:rc::olmes:full=210d026faf9955653af8916fad021475a3f00453,mmlu:rc::olmes=c30699e8356da336a370243923dbaf21066bb9fe,hellaswag:rc::olmes:full=55aa56627db098098f50549e650a00be2684f4bf,lambada=900124bf3b8235c6daf21033af9948b3f07346c4"
   ```
   The command of `PREREG_1.md`, with its shard and its four dataset pins (Lambada's added 2026-11-09); smoke builds 9 and 11 showed that a pin reaches the loader.
   This calls `pg run` directly, so the job stays in the active registry: run `./infra/aws_pg/pg ack results/bytegraft/season_build/1/1`
   right after the launch (`infra/aws_pg/operations/2026-11-09_reconcile_agent_and_bytegraft.md`); `bg_launch.sh` does it for the
   other bytegraft launches.
4. Round 1 stage A, then B, then pre-registration 2. Then `hnetroom`, round 2, rounds 3 to 5 with 5, 3 and 3 editor runs, and the one held-out read. The results table and lessons go to `results/bytegraft/board/`.

## 8. Lessons the hard way, each cost a run

- `pg run` with no `--weights` syncs the whole 170 GB cache and fills the disk. Always pass `--weights`, even just the tokenizer.
- The launcher passes `--args` through a shell, which strips JSON quotes. Use plain flags (`--fit-steps`, `--fit-tokens`).
- `datasets` reads the offline flag at import. Call `hf_online_setup()` before importing it.
- `benjamin/execute` holds English as a split (`split="eng"`), not a config.
- `oe_eval.run_eval` imports every model backend. Load tasks through `bytegraft_fold.load_task` with `no_judges()`.
- ARC's primary metric is `acc_uncond`: conditional minus unconditional log-likelihood. `bytegraft_fold` handles it.
- `pytrec_eval` and Triton need Python headers; the bake installs them first.
- Reentrant gradient checkpointing silently dropped the backward pass. A 49 KB/s "rate" was false. Assert every tensor received a gradient.
- Run each memory-hungry cell in its own process, so one OOM does not hide the next. The GPU stays held by the parent otherwise.
- bwrap's PID 1 exposes its parent's environment. Start bwrap from a scrubbed environment (`sandbox.scrubbed_env()`).
- The L40S quota is shared with other sessions: 32 vCPU now, a request for 96 is open. `bg_launch.sh` retries on no capacity. p5 (H100) had no capacity on 2026-11-06.
- A miniature folder that cuts a file hides the faults in the rows it cuts. `bank/mini_7` kept the first 2,000 rows of `d_o.jsonl`; row
  517 of smoke 8's file holds U+2028, which `str.splitlines()` splits on, so the rehearsal would have passed and the real stage A would
  have stopped (2026-11-09). Every `.jsonl` reader now goes through `bytegraft_items.read_jsonl`, which splits on "\n" alone.
- A launch that does not write its own command cannot be repeated. How smoke build 7 was launched could not be recovered; every
  bytegraft job now writes `out/args.json` first thing (2026-11-09).
- A dry run on one device cannot show a fault between two devices. Every fake runs on the CPU; the first GPU step of the rehearsal
  stopped on a CPU accumulator meeting `cuda:0` (2026-11-09).
- A known-answer test whose donor holds the answer as a weight difference is solved by subtraction. The R1 preflight (`r1_pre_1`,
  2026-11-09) found the 300 planted columns as F − F_def in four turns, for $0.23: it tested the tools and the meter, not the method
  (opening O19).
- The goal text decides the method. The first editor run from S (`explore_pre_1`, goal text v3, 2026-11-09) was told every tool
  is open, had tool names and no reference, read source for six turns, then fit a gradient ranking of 1,600 neurons: the
  comparison, not the method. Goal text v4 states the method and carries a tool reference.
- Launch rules of 2026-11-09/10 (§0 (d)), one per line:
- A pre-flight with dollar, turn and seconds caps comes before any full-length editor run; its conversation, `tool_use.jsonl` and
  first commit are read before the full run.
- The goal text is an instrument and is reviewed like code: v3 named no per-item tool and the editor ran a gradient fit; v4 named
  the method and the editor made 321 `head_patch` and 286 `patch` calls.
- A gain is reported as the method's only after a scripted arm at equal size, items and fit tokens (`matched_1` tied
  `explore_pre_2` on `check`, −0.75, −2.71 to 1.21).
- A claim about interaction or location is made on a continuous readout: accuracy put the body split's interaction at most of the
  gain, log-odds at about 38%.
- g6e.4xlarge first for any job that loads S, F and O: GPU test run 1 was killed by the host's memory on a 64 GB g6e.2xlarge.
- A file passed to a job is on S3 or under a path `pg.py` ships (`config.SHIPPED`): `matched_1m_2` died at boot on
  `--beat studies/...`. `bg_launch.sh` now refuses such an argument.
- A known-answer test must not be solvable by subtracting the two weight files (`r1_pre_1`, opening O19).
- A reference is not a ceiling until it is measured: F's whole body in O (26.00) was written as W2's ceiling, and three patches fitted
  inside S read 29.25 to 33.92 on O (`o_transfer_1`, 2026-11-10).
- An unfitted copy of the donor's values on a chosen support can lower the score; a support is judged after a fit (`o_transfer_3`:
  F's values on the editor's and the ranking's supports read 16.42 and 17.92 on O, below O's 22.00).
- A launch worktree must not change its checkout while a launcher is still retrying from it: `pg.py` `package_code` packs the working
  tree's `infra/` at each launch attempt, so a later try ships whatever is checked out then (2026-11-10).
- The comparison is run in the field's own form before it is believed weak: low rank at the default rate 1e-5, not in PEFT's form,
  read +3.00 on `check` (`m1m_lora_svd_1`); LoRA in PEFT's form at rate 1e-4 read +17.62 (`m1m_lora_lr1e-4_1`, 2026-11-10).
- The form of the change (rank-1 terms on every matrix) mattered more than which units were chosen: at about 10⁶ numbers the gradient
  ranking beat random neurons by 4.04 points on `check`, and LoRA beat the gradient ranking by 9.92 (2026-11-10).
- A new launch worktree needs the `.pgvenv` link, and a launch log is read after its first attempt: three launches retried a missing
  interpreter for one to two hours each (2026-11-10, `explore_pre_3`, `o_transfer_5`, `gpu_smoke/7`; no instance, no cost;
  `infra/aws_pg/operations/2026-11-10_pgvenv_launch_loop.md`).
- The editor's tool must train in the same form as the comparison it is asked to beat: `fit_terms` had no α until `2dd69de84`, so an
  editor refitting LoRA terms would have trained in another form than the LoRA arm it was compared with.

## 9. Laptop dry runs

The session's local test venv lived in a temporary folder and is gone. Recreate one with Python 3.13 (`/opt/homebrew/bin/python3.13 -m venv <dir>`; torch has no 3.14 wheel yet) and `torch safetensors anthropic sacremoses zstandard numpy pandas pyarrow datasets scipy sentence-splitter`, then from the worktree:

```bash
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_core --out <dir>      # BYTEGRAFT_DRYRUN_CORE_OK, 742 checks
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_harness               # BYTEGRAFT_DRYRUN_HARNESS_OK, 30 scenarios
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_arms --work <dir>     # BYTEGRAFT_DRYRUN_ARMS_OK, 1,896 checks
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_reader --work <dir>   # BYTEGRAFT_DRYRUN_READER_OK 140 checks: the reader runs R-A and R-B and the two control runs, fake SDK client, no network
# the GPU smoke test's runner alone, on the arms dry run's item-set folder and look2 stand-in rows (the arms run calls it too, with --plant-failure):
BG_FAKE_BANK=<dir>/bank PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_gpu_smoke --out <o> --work <w> --season 1 --bank <dir>/bank --core infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core --device cpu --rungs 316,1000,3160,10000 --fit-json '{"steps": 2, "batch_c": 2, "batch_o": 2, "max_tokens": 400}' --decode-procs 2 --state-dir <s> --guards picks --twin <dir>/twin --dev-per-task 4
# the offline run of bytegraft_look2, on the arms dry run's item-set folder (copy <dir>/bank aside first; the fake core reads BG_FAKE_BANK):
BG_FAKE_BANK=<bank> PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_look2 --part twin --core infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core --bank <bank> --out <o> --work <w> --per-task 2
BG_FAKE_BANK=<bank> PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_look2 --part fits --core infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core --bank <bank> --out <o> --work <w> --per-task 2 --tokens-scale 1e-4
```

Counts after the sixth review (2026-11-09, Python 3.13.11, torch 2.15.0): core 742 checks, harness 30 scenarios, arms 1,896 checks, reader 140 checks (at `f0f65e052`, C63 and the outcome rule: arms 1,894; at `c9a366a58`, record versions: core 740, arms 1,887; at `d3bec8534`, the fifth review: core 735, arms 1,886; at `d02358e19`, B9 to B11: core 734, arms 1,885; at `e74c15c0c`, the fourth review: core 728, arms 1,883; at `161b91270`, the third review, O16 and C61: core 725; at `b4db1863c`, C58 and C59: core 717, arms 1,880; at `565783b05`, the memory fixes: core 707, arms 1,878; at `9ad9e0b4a`, O13: core 705, arms 1,868; at `ce6db919b`, the GPU smoke test: core 702, arms 1,867; at `b55c8f80b` and `dd22e5473`: arms 1,863; at `6baa6b2bc`, the `.jsonl` fix: core 694, arms 1,853; at `0a41ec76a`, C53: arms 1,843, reader 139; at `119db271f`, C52: core 683, arms 1,835; at `b0051894d`, C51: core 663, arms 1,649, reader 133; at `6886a06cf`: core 626, arms 1,647). The harness's timing scenario `cell_idle` failed once and passed on two reruns on 2026-11-09; `look2` prints `BYTEGRAFT_LOOK2_TWIN_OK` and `BYTEGRAFT_LOOK2_FITS_OK` and counts no checks (its `metrics.json` reads `finished`, 10 and 13 steps). The arms run prints one traceback, a read worker's message from the registered failing input at `bytegraft_dryrun_arms.py` `test_readers` (a state with a tensor the model lacks), which the run expects.

## 10. For the user

- **Decisions D1 and D2 (2026-11-08): decided by the coordinator on 2026-11-09** on the owner's word (§2): D1, two Fable 5.1 editor runs paired against round 3's Opus repeat pair; D2, the editor stays an API agent with a kernel on the instance. Both are written out in §0.
- SSM holds two of the three Anthropic keys. This session's rehearsal and test runs have used about 6 billed GPU instance-hours of the 200 so far (about 6 at 15:00Z, see `infra/aws_pg/operations/`), and the plan's own total is 180 to 193 (`SPEC.md` §16), so the rehearsal chain uses most of the slack.
- **The third Anthropic API key is coming.** When it arrives, put it in `~/.config/interp_research/keys.env` and in SSM as `/pg-lineage/bytegraft/anthropic-key-3` (SecureString). Add its row to `infra/operations/credits/ANTHROPIC_KEYS.md`. The editor role already reads `anthropic-key-*`.
- **Review staging:** `~/.claude/context-staging/CLAUDE.md` removes the two-agents-at-once limit and adds the no-limits rule.
- Decide whether BYTEGRAFT gets a GitHub ticket. NEURONLINEAGE got issue #132.
- The 96-vCPU quota request for G instances is open (case opened, current quota 32).

## 11. Infrastructure inventory

| item | name |
|---|---|
| roles and profiles | `pg-bytegraft-editor-role` / `-profile` (reads `anthropic-key-*` only), `pg-bytegraft-seal-role` / `-profile` (seeds for the item sets, held-out bucket), `pg-instance-role` (neither) |
| held-out bucket | `pg-bytegraft-sealed-769063704696`. Only the role `pg-bytegraft-seal-role` reads it |
| SSM | `/pg-lineage/bytegraft/anthropic-key-1`, `anthropic-key-2`, `season-seed` (never read), `season-seed-smoke` (throwaway) |
| word sources | `s3://pg-lineage-769063704696/results/bytegraft/bank/sources/`. CUTE TSVs come from `Leukas/CUTE` `4238eaa3` at build time |
| item-set folders | `bank/season_0/` (smoke words, coordination tests), `bank/smoke_7/season_1/` (throwaway seed, full size), `bank/mini_7/season_1/` (8 per task) |
| spend | key 1 is at $189.25 by the usage log after the live editor smoke run (`results/bytegraft/smoke/t3/llm_1`). Every run gets a row in `infra/operations/credits/ANTHROPIC_KEYS.md` |

## 12. Added 2026-11-07, after the handoff

- **The field moved.** Follow-ups to the weight-space programming post report that its Qwen3.5-0.8B MATH-500 gain is mostly a loop fix. Our E2 measured the same on 2026-11-03 and 04. The reported boundary: edits work on one localized failure, and adding a skill is open. BYTEGRAFT tests exactly that boundary, so say so when positioning results. Record: `LIT_surgery.md` §8, last subsection.
- **Before pre-registration 1:**
  - Read the primary sources behind those rows; most are read only as search summaries.
  - Search again for "WeightLoop", arXiv 2611.07319, which may be close to class `N` recipes.
  - Decide whether R1 (planted-defect control) and R2 (editor-model arm) from `IDEAS.md` enter round 1 or round 3.
- **Still open:** the user's answer on whether the no-limits rule covers the editor's per-run allotment (§7, step 1). The working rule is in `JOURNAL.md` 2026-11-07.
- **2026-11-07, later:** the two-lens review (`review_2026-11-07_lenses.md`) and SPEC v2.5. WeightLoop read (`LIT_surgery.md` §8): it does not pre-empt W1. R1 is the known-answer run; R2 waits for round 3 or later. The essay's "bitter lesson" line and the umbrella-to-bee quotes are in `SPEC.md` §0 and the review.
- **Unrelated to BYTEGRAFT:** a hackathon side project tested the SubQ API on 2026-11-07. Nothing here depends on it.

## 13. §0 as it stood on 2026-11-09 (history)

No round has run. Read, in this order: `MISSION.md` (the mission, working rules 1 to 9, the words we use), `SPEC.md` v2.7 (§1.1 C26 to C46 list what changed; §8 "Stage A as the code runs it" lists where the code still differs), `openings_2026-11-08.md` (what the preliminary measurements opened), `adoptions_2026-11-08.md` (Fable's decisions A1 to A19 and L1 to L7, and the two decisions for the user), `instruments_2026-11-08.md` (the teacher-forced scorer's zero, its cause and fix; §9, the review's findings with their status and every instrument's known-answer check), `review_2026-11-08_instruments.md` (the adversarial review of the per-item instruments), `research_pass_2026-11-08.md` (research pass 1, merged into `LIT_surgery.md` §9).


**Where things stand at `40a939be7`, 2026-11-09 19:10Z. Start here.**

The code is at `40a939be7` on `research/bytegraft` (pushed: no). Dry runs there: core 742, harness 30, arms 1,896, reader 140
(§9). Today: two memory faults fixed and measured (GPU test runs 2 to 4); six reviews, each finding's status in
`instruments_2026-11-08.md` §12 to §17; research pass 3 and its adoptions; openings O9 to O18; predictions up to Y42 (`SPEC.md` §15);
SPEC changes up to C63; record versions for resumed reads; `PREREG_1.md` lists what the rehearsal already read. Readings: `JOURNAL.md`.
Later on 2026-11-09, at `5008091de`: R1 made launchable (goal text v3, no data folder, C(F) read on R1's own `dev`, `--model`, the
kernel's logs copied during the run, `launch_r1.sh` passing extra arguments), the reader's `--max-dollars` and any results-table prefix,
round 2's kept set as its default. Dry runs there: core 742, harness 31, arms 1,898, reader 147. Nothing of it has run on a GPU.

Running: the rehearsal's stage A step `r1a_4`, instance `i-05b044c78821b7c8d` (g6e.4xlarge, us-east-1d), launched 15:39:03Z from
`../interp_research-bytegraft-launch` at `c9a366a58`; step prefix `results/bytegraft/smoke/rehearsal_2/r1a_4`, results table
`results/bytegraft/smoke/rehearsal_2/board/`, item set `results/bytegraft/bank/mini_8/season_1/`. The local `rehearse.sh` chain that
launched it was stopped on purpose at 16:01:36Z, so it cannot launch `r1b_1` from the old commit; the instance runs on.

Next, in order (the owner's decision of 2026-11-09, `JOURNAL.md`):
1. When `s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/r1a_4/STATUS` reads `exit=0`: move
   `/Users/abaybektursun/projects/interp_research-bytegraft-launch` to `5008091de` or later (detached, clean; `40a939be7` would run every
   round 2 arm, not the kept set), and from there run
   `BG_TYPES=g6e.4xlarge bash studies/bytegraft/scripts/rehearse.sh <log folder> r1b_1 r2_1`. The step prefixes must be fresh; `r1b_1` and
   `r2_1` have never launched. If STATUS reads `exit=1`: read `job.log`'s traceback, fix it here, have the fix reviewed, and relaunch stage A
   as `r1a_5` on the same table.
2. R1, decided by the coordinator on 2026-11-09: smoke_7's items (1,200 `dev`), no data folder (its ranking by ‖Δ(n)‖ holds about 60 of
   the 300 planted neurons), goal text v3, C(F) for the pass rule read by the job on the same `dev` items (`out/r1_dev.json`, `r1_pass` in
   `metrics.json`). It needs nothing from the rehearsal. From a launch worktree at `5008091de` or later:
   - Preflight: `BG_LOG=<log> bash studies/bytegraft/scripts/launch_r1.sh r1_pre_1 1 1 --limit-dollars 2 --limit-turns 10 --limit-seconds 1800`.
     Read under `s3://pg-lineage-769063704696/results/bytegraft/r1/r1_pre_1/out/`: `r1_dev.json` (before the first turn), `config.json`,
     `conversations/1.json`, `turns/`, `cells.jsonl`, `metrics.json` `meter`. Stop and fix if F_def's `dev` score is not below F's by more
     than 2 points, the goal text's numbers differ from `r1_dev.json`, a turn's model is not `claude-opus-5-5`, or refusals or kernel
     crashes appear.
   - Then R1: `BG_LOG=<log> bash studies/bytegraft/scripts/launch_r1.sh r1_1 1 1` (10,800 kernel seconds, 250 turns, $25). The outcome is
     `metrics.json` `r1_pass` and `r1_reasons`.
3. The editor's attention tools (`../interp_research-bytegraft-attn`, branch `research/bytegraft-attn`): merged after review and one GPU
   test run, before round 3.
4. Pre-registration 1's tag `bytegraft-freeze-1`, with `PREREG_1.md`'s open lines filled (Y39, Y41, Y42 read by `r1a_4`); the item-set
   build with the real seed (`PREREG_1.md`, the build command); round 1 stage A on the real item set, on g6e.4xlarge; the reader's R-A,
   with `--count-only` first.
5. Stage B and R-B; round 2 cut to about half; round 3 with the attention tools.

Worktrees: `../interp_research-bytegraft` (this one, branch `research/bytegraft`): all code and documents. `../interp_research-bytegraft-launch`:
rehearsal launches, detached at the commit it launches. `../interp_research-bytegraft-launch2`: GPU test runs, detached likewise. The review
worktree: read only. Nobody edits a launch worktree; code reaches a launch only through a new detached commit there.

SSM holds two of the three Anthropic keys (§10).

Open work for the editor before round 3 (written out below): the massive-activation scan (M7), the detector-neuron tool (M8), and the
edit-row gradient arm (M9), decided at round 2's planning with its cost. From opening O18, not built now: a target for the per-item
tools that reads the boundary decision at the row before j* on the 18 items whose answer parses differ from C-1 on; and O13 read on the
`dev` items, so each editor's first-divergence row carries a flag.

| step | state | artifact |
|---|---|---|
| 1. The renewal: no fixed budget, health checks at intervals | done | commits `4549da086`, `081f2c884`; `results/bytegraft/lease/1/` |
| preliminary measurements, `look2` `--part twin`, 2026-11-07 | done: the agreement check, `decode` throughput, L8, R1's defect, the per-layer count of the most-changed neurons | `s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/metrics.json` |
| the teacher-forced scorer's zero | cause found and fixed, commit `948262231`; the fixed scorer has not been rerun on the real model | `instruments_2026-11-08.md` |
| 2. The rehearsal on the miniature item-set folder | pending | §7 step 2 below |
| `look2` `fits` (L4 to L6) | pending; about 6 GPU-h by the job's docstring | `scripts/launch_look2.sh 1 fits` |
| R1, the known-answer run | pending; F_def uses 300 neurons. Before it runs: review C1 (score the standing commit's reasons) and C6 (`unexplained`, `changed_outside_neurons`), SPEC v2.7 C43 | `scripts/launch_r1.sh` |
| the editor's per-item instruments, and checks for the eight instruments that had none | done, commit `f40a466e5`; dry runs core 472, harness 30, arms 1,515 | `instruments_2026-11-08.md` §9.2 |
| adversarial review of those instruments | done, commit `bd24152a1`: 1 finding would give a wrong number in round 1 (W1), 8 could, 6 need a GPU, 5 change no number | `review_2026-11-08_instruments.md`; status of each in `instruments_2026-11-08.md` §9.1 |
| stage A's reads in code | done, commit `b217c9cd3`, run on fakes only; dry runs core 495 checks, harness 30 scenarios, arms 1,586 checks | `infra/aws_pg/jobs/bytegraft_round1.py`; `SPEC.md` §8 |
| SPEC v2.7 | done, documents only: `attribution` for `direct_effect`, the A18 check defined, the three reads before A1, entry fields, the code's stage A written in | `SPEC.md` §1.1 C40 to C46 |
| code fixes of 2026-11-08 | done: the editor's data folder holds the neuron map and the layer map, round 1 reads by `decode` in the job and three workers, `attribution` renamed and refused without a recorded check, entry fields of C43 (`2c9db5965`); the folder's leak filter (C47) and the worker count from free memory (C48) (`b8926b9b8`) | `SPEC.md` §8, "Stage A as the code runs it", rows 13 to 19 |
| adversarial review of stage A's code | done, commit `53112e467`: 1 finding would give a wrong number in round 1 (W1, the deciding row predicted the gold's leading space), 7 could, 5 need a GPU, 5 change no number | `review_2026-11-08_stage_a.md`; status of each in `instruments_2026-11-08.md` §10 |
| the stage A review's fixes | done, the commit after `53112e467`: the deciding row predicts the first gold byte that is not a space (C49); the check on `attribution` ablates every neuron and needs 200 above the spread (C50); A3's check on 72 items stops the job; the dose match over one item set; keystone-free random sets; A5 without the BOS row; the item-set folder a required launch argument; `check` rounded in the editor's data folder; dry runs core 626, harness 30, arms 1,633. Open: stage A review U1, U2, U3 (the GPU reads them), §16 not recomputed (N2), reason rows written with plain `open()` (N3) | `SPEC.md` §1.1 C47 to C50, §3.8, §8; `JOURNAL.md` |
| round 1 stage A | **ready to launch, pending the user's word.** `BG_LOG=<log file> bash studies/bytegraft/scripts/launch_round1.sh <attempt> A <item-set folder>`, the folder an S3 prefix ending in `/`; for the first attempt with the season's folder: `BG_LOG=/tmp/bytegraft_r1a_1.log bash studies/bytegraft/scripts/launch_round1.sh 1 A s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/`. The script passes `--twin` and `--planted` (look2's stored rows and `metrics.json`). The job opens with `dev` and `check` reads, so the folder it names must hold the season's items built with the real seed (pre-registration 1, §7 step 3). Before A1, in order: the empty patch `R1.empty`; the deciding-row check at the deciding row against look2's stored `decode` rows (tolerance 1e-4; a mismatch stops the job); S and F on the 1,200; the keystone list | `SPEC.md` §8 |
| preparation of 2026-11-09, nothing on a GPU | done: three faults found by reading (`JOURNAL.md` 2026-11-09) | the rows below |
| `rehearse.sh` brought to the real launch's arguments | done, commit `56646af37`: O's weights (`models--allenai--OLMo-2-0425-1B`, which the O reads load), `--twin` and `--planted` (look2's stored rows and `metrics.json`) for the round 1 steps, as `launch_round1.sh` passes them; not run | `scripts/rehearse.sh` |
| Y36 and the predictor-bit record | done, commit `25549e34e`: the deciding-row check records whether the predictor's bit at C-1 with the space ahead equals the forced step's class, one predictor forward per spaced item; prediction Y36 written before data | `stage_a.json` `v26.deciding_row_check.predictor_bit_at_C1`; `SPEC.md` §8, §15 |
| `--dataset-pins` in the plain form `alias=sha,alias=sha` | done, commit `25549e34e`: the launcher's shell strips JSON quotes (§8); JSON still accepted | `bytegraft_season.parse_pins` |
| suite pins reach their subtasks; OLMES reads `revision` | done, commit `c34838eaf`: a pin keyed by `arc:rc::olmes:full` (2 subtasks) or `mmlu:rc::olmes` (57) now reaches each subtask; OLMES at `b501f111` passes a task config's `revision` to `datasets.load_dataset` (`oe_eval/tasks/base_task.py:178`) | `bytegraft_fold.task_config` |
| pre-registration 1 | drafted, not tagged: commits `163ed3586` and `c34838eaf`; the tag `bytegraft-freeze-1` goes on the commit that holds it, right before the item-set build | `PREREG_1.md` |
| the reader runs R-A and R-B and their control runs | built with their dry run and launch script, merged (`c0c7048ab`); `check` values follow §5.4, R-B's added inputs and the copy of R-A's diagnosis to the results table, commit `6886a06cf`; not run | `infra/pg/bytegraft_reader.py`, `scripts/launch_reader.sh`, `scripts/READER_BRIEF.md` |
| laptop dry runs | green at `6886a06cf`: core 626 checks, harness 30 scenarios, arms 1,647 checks, reader 133 checks; `look2` offline `twin` and `fits` pass | §9 |
| the deciding row moves to S's first wrong byte (C51) | done, commit `b0051894d`, run on fakes only: j* is S's first wrong answer byte under `decode` (C49's byte when S is right), read on the prompt plus gold[:j*] on `generate`'s parse; every per-item instrument takes `offset=`; the deciding-row check compares at j*; dry runs core 663, harness 30, arms 1,649, reader 133. The measurement: S's first error is at C49's byte on 127 of the 350 items F gets right and S wrong | `SPEC.md` §1.1 C51, §3.8; `JOURNAL.md` 2026-11-09; `instruments_2026-11-08.md` §11 |
| research pass 2 and openings O9 to O12 | merged (`0b8af51ca`): `research_pass_2026-11-09.md`, `openings_2026-11-09.md`, `adoptions_2026-11-09.md` (B1 to B8, M1 to M5), `results/look2_first_errors/` | `adoptions_2026-11-09.md` |
| C52: margins (B4), the forced first divergence read with Y37 (B2, B3), the first-divergence table (B1, B6), the strict scorer in every table (B5), unchanged entries of Δ (B7), W1 restated (B8) | done, the commit after `0b8af51ca`, run on fakes only; dry runs core 683, harness 30, arms 1,835, reader 139 | `SPEC.md` §1.1 C52, §2.1, §2.2, §3.3, §8, §15 Y37, §16; `instruments_2026-11-08.md` §11.1 |
| C52 committed | `119db271f` | as above |
| the review of C51 (`review_2026-11-09_c51.md`) and the coordinator's decisions | done, the commit after `119db271f`, run on fakes only: the deciding-row check against this job's own rows with the invariant (C1); A18's children given j* (C2); `patch`'s prefix fields (C3); SPEC C53, the float-rounding rule for the deciding-row and A3 checks, with the ieee diagnostic (U1); the forced-parse comparison in the O10 read (U2); `dose_match` records "not matched" (U3); N1 to N7. Dry runs core 694, harness 30, arms 1,843, reader 139 | `SPEC.md` §1.1 C53, §3.8, §8, §16; `instruments_2026-11-08.md` §12 |
| the first launch: the smoke build of the item set (smoke 8) | done, `exit=0` at 09:12:58Z 2026-11-09 on `i-0e5e9894dd35fa334`, about 9 billed minutes of r7i.2xlarge; every seed-decided file byte-identical to smoke 7's; it found the `.jsonl` read fault (U+2028 inside a row; `splitlines()`), fixed on the reader side with `out/args.json` in every job and the rehearsal moved to `smoke/rehearsal_2/` and `bank/mini_8`, the commit after `0a41ec76a`; bytegraft launches leave the active registry at launch (`bg_launch.sh`) | `JOURNAL.md` 2026-11-09; `results/bytegraft/smoke/season_build/8/1/`; `infra/aws_pg/operations/2026-11-09_reconcile_agent_and_bytegraft.md` |
| the second review, of the C52 and C53 code (`review_2026-11-09_c52_c53.md`), and the coordinator's decisions | done, the commit after `6baa6b2bc`, run on fakes only: SPEC C54 (an S item with no stored position stops the deciding-row check; Y37's population 321 of 350, the items whose first wrong byte is the last gold byte left out; the editor's table shows the strict read on `dev` only; first-divergence rows with a drawn `check` word leave the folder's copy; the reads that decide nothing run after A1); the ieee child loads S alone; 5 items per task by seed; `stage_a_forced.json` counts only; `generate`'s processor list checked in the forced read; dry runs core 702, harness 30, arms 1,863, reader 140 | `SPEC.md` §1.1 C54, §8, §15 Y37; `instruments_2026-11-08.md` §13; `JOURNAL.md` 2026-11-09 |
| the rehearsal's first step, `smoke/rehearsal_2/r1a_1` | stopped 12 minutes in, in `R1.S`'s `realized_change`: a CPU accumulator met the residuals on `cuda:0`; fixed in the commit after `b55c8f80b`, with every tensor constructor of the library and the round jobs read for the same fault (none other found); `bytegraft_venv.ensure` now stops `unattended-upgrades` and the apt-daily units before `apt-get` and waits up to 600 s for the dpkg lock (smoke build 10's first attempt died at boot on it) | `JOURNAL.md` 2026-11-09 |
| the GPU smoke test (SPEC §13.3) | built, commit `ce6db919b`: `infra/aws_pg/jobs/bytegraft_gpu_smoke.py`, `scripts/launch_gpu_smoke.sh <attempt> <item-set folder>`; on the arms fake 98 tests, all passed but the planted failure and the one test behind it. Launch requested from the pinned worktree at `ce6db919b`; no file under `results/bytegraft/gpu_smoke/` at 11:09Z, so its state is not known here | `JOURNAL.md` 2026-11-09 |
| smoke builds 9, 10 and 11, and Lambada's pin | done 2026-11-09: 9 (a nonexistent ARC revision) and 11 (a nonexistent Lambada revision) stopped on `RevisionNotFoundError`, so a pin reaches the loader; 10's first attempt died at boot on the dpkg lock, its second passed with the four pins, every file equal to smoke 8's but `revisions.json`. `PREREG_1.md` and §7 step 3 carry `lambada=900124bf3b8235c6daf21033af9948b3f07346c4` | `JOURNAL.md` 2026-11-09, the first launches |
| the rehearsal's second step, `smoke/rehearsal_2/r1a_2` | running at 11:09Z: g6e.2xlarge `i-03aba4640ca63b31b`, launched 10:43:03Z from `dd22e5473`; `job.log` and `heartbeat.jsonl` written at 11:09:13Z; the results table holds `R1.S`, `R1.empty`, `R1.F`, `R1.F2` (11:03:45Z) and `stage_a_bases.json` (11:06:41Z). First rows in the JOURNAL, exploratory | `results/bytegraft/smoke/rehearsal_2/` |
| the deciding-row check's first reading on the real models, and opening O13 | `r1a_2`, 11:12:24Z: "equal within float rounding" over 2,357 items, Y36 999 of 999 (S) and 956 of 956 (F), bases equal to look2's; `parse_differs_S_F` 332 of 1,157 became O13, the parse swap after O10 with Y38 (SPEC C55), in code in the commit after `4ecbac67a`, run on fakes only; dry runs core 705, harness 30, arms 1,868, reader 140 | `JOURNAL.md` 2026-11-09; `openings_2026-11-09.md` O13 |
| GPU smoke test 1 and the memory faults | test run 1 (`ce6db919b`, g6e.2xlarge, about $2.71): 80 of 98 tests recorded, 76 passed; a read worker died of GPU memory at `stageA.keep_curve`, the job was killed by host memory in `stageA.o_reads`. Fixed in the commit after `9ad9e0b4a`: the per-read worker count with the allocator's free blocks returned first (C48 amended), a dead worker's exit code and stderr in the error and its pool thrown away, the SVD table freed after `save_svd`, the library's reference to the last candidate state dropped after each entry, the memory record per read and per test, `--tests`. Stage A and the GPU smoke test run on g6e.4xlarge (`BG_TYPES`, default `g6e.4xlarge,g6e.2xlarge`) until a measured host peak under 50 GB. Also C56 (tied bits in the parse checks) and O14 (A18 at layers 0, 5, 10; C57, Y39) | `infra/aws_pg/operations/2026-11-09_gpu_smoke_1.md`; `JOURNAL.md` 2026-11-09 |
| opening O15, the kinds, the margin target | done in the commit after `5a6fee4f8`, run on fakes only: `edit_row` and `kind` in every first-divergence row of the editing tasks and the kinds counted per task (C58, Y40); `attribution` and `ablate_effect` with `target="margin"`, A18 recording both Spearmans (C59); `results/look2_first_errors/failure_kinds.py` and its output | `openings_2026-11-09.md` O15; `JOURNAL.md` 2026-11-09 |
| the third review (`review_2026-11-09_o13_to_c59.md`), O16 and C61 | done in the commit after `b4db1863c`, run on fakes only: O13's answer-bits-only swap with Y38 amended (U1); C56's tied-read count (U2); each worker's peak GPU memory in the record (U3); the sixth kind and N2 to N6; `rows="all"` on `ablate_effect` and `attribution`, the all-row check at layers 0, 5, 10 and 15 with Y41 (C60); the copy map reads the margin and Y30 is read only with 50 nonzero scores (C61) | `instruments_2026-11-08.md` §14; `SPEC.md` §1.1 C60, C61; `openings_2026-11-09.md` O16 |
| research pass 3 (`research_pass_2026-11-09b.md`) and the coordinator's decisions | done in the commit after `e74c15c0c`, run on fakes only: B9, verified recall and slope beside every A18 Spearman; B10, the every-row guards (cancellation ratio, row-0 share, `ablate_effect` rows `all_but_first` and `first`, 40 more forwards per checked layer); B11, the body swap split into attention and MLP after A3 (SPEC C62, Y42, opening O17); M6 to M9 recorded with when they are decided | `adoptions_2026-11-09.md` (research pass 3); `LIT_surgery.md` §9 (29 rows); `SPEC.md` C62, Y42; `openings_2026-11-09.md` O17 |
| **launches come from pinned worktrees** | since `r1a_2`, every launch is made from a detached worktree at the commit it runs: `../interp_research-bytegraft-launch` (the rehearsal, at `dd22e5473`) and `../interp_research-bytegraft-launch2` (the GPU smoke test, at `ce6db919b`). The rule: nobody edits those two worktrees; code changes are made in this worktree on `research/bytegraft` and reach a launch only through a new pinned worktree at a named commit | coordinator, 2026-11-09 |
| next | see "Where things stand" above | |

**The preliminary measurements of 2026-11-07,** on the 1,200 published CUTE items of the smoke item-set folder (100 per task), by `decode`, all exploratory, keys under `steps` of the `look2` metrics file above: C(S) 23.83 (`twin_S.C_decode.C`), C(F) 54.33 (`twin_F.C_decode.C`), a gap of 30.5. S with F's body 42.3, S with F's decoder 13.6, the weight average at α 0.5 31.5 (`twin_swap_body`, `twin_swap_decoder`, `twin_alpha_0.5`, as read in `openings_2026-11-08.md`). `decode` 0.22 s per item on one process (`twin_S.s_per_item_decode`), 8.69 items per second with four processes against 4.48 with one (`throughput.4.items_per_s_total`, `throughput.1.items_per_s_total`). O 22.0, O with F's body 26.0 at α 1 and 27.1 at α 0.5 (`L8.O.C`, `L8.O_with_F_body.C`, `L8.O_with_F_body_alpha_0.5.C`). R1's defect drops C(F) by 3.58 points at 100 neurons and 5.42 at 300 (`R1_defect.100.drop`, `R1_defect.300.drop`), so F_def uses 300. The teacher-forced scorer read 0 on every task on every state; agreement 0.457 to 0.864, speedup 1.6 to 1.8 (`G_TWIN.verdict.same.agreement_min`, `G_TWIN.verdict.same.speedup_min`), so it is cancelled and `decode` scores everything.

**The teacher-forced scorer's cause and fix** (`instruments_2026-11-08.md`). The parse in `decode_tf` never set the last prompt byte's boundary under the "next" convention (`mask[0, C - 1] = False`), so the first answer rows read the body output of the patch before the prompt's last patch; `decode` has a boundary there on 1,200 of 1,200 items. Under "same", each bit landed one position early. Two more faults: the byte was the argmax of the folded probabilities, not the folded argmax over all 520 classes, and the saved boundaries were replaced after the last forward. Fixed in `948262231`: z_{C-1} is set as `generate`'s forced step sets it, "same" raises, the byte is the folded argmax over 520 classes, and the loop stops before replacing the mask. `test_decode_tf_known` checks it against `decode` on a fake whose forward and `generate` agree, and both old rules must fail it. Its agreement, stability and speedup on the real model are unmeasured until a rerun of the agreement check.

**Two decisions, open on 2026-11-08, decided by the coordinator on 2026-11-09** on the owner's word of that day, "No there are no decisions that are mine. You are working autonomously." (§2):
- **Decision D1, the editor model: decided 2026-11-09 by the coordinator.** Two editor runs on Fable 5.1 paired against the Opus repeat pair of round 3 at the same angle, P0 and allotment; the model id taken from the API's model list at launch; the cost written in round 3's PLAN.md before they run. The text as written on 2026-11-08 follows. MaceTenth's README reports weight writing by model: Breakout 500 (Fable), 55 (Opus), 10 (Sonnet); which-game reading 4 of 4 for Fable, Opus and Sonnet, 1 of 4 for Haiku. If the editor model matters that much, the choice of Opus 5.5 as the editor is the single largest lever in the plan. Option: two of the editor runs on Fable 5.1 through the API, inside the $400 soft ceiling, paired against two Opus runs with the same P0 and allotment. The model id is not typed from memory; it is taken from the API's model list at launch time. (Adoptions wrote "two of the twelve"; SPEC v2.6's rounds hold 11 editor runs.)
- **Decision D2, the editor's execution substrate: decided 2026-11-09 by the coordinator.** The editor stays an API agent with a kernel on the instance: built; sandbox check 20 of 20 at `results/bytegraft/smoke/sandbox/3`; live run 9 turns, $0.147, at `results/bytegraft/smoke/t3/llm_1`. The options as written on 2026-11-08: API agent with a kernel on the instance (recommended), or a Claude Code subagent driving the instance.

**Open work for the editor, before round 3 (adoptions M7 and M8 of `adoptions_2026-11-09.md`, from `research_pass_2026-11-09b.md`).**
Each is built during stage A with its own known-answer checks and a review, and goes to the editor only after both.
- **M7, proposal 4: a massive-activation scan of both bodies and a list of neurons not to edit.** On 20 items, per layer, the largest
  |residual| per row, and the neurons whose `down_proj` write at row 0 exceeds 100 times the layer's median write; the list goes in the
  editor's data folder as not to be edited, and A18's Spearman is reported with and without them. References: Sun, Chen, Kolter, Liu,
  arXiv 2402.17762 (§1 to 3; zeroing four massive activations took WikiText perplexity from 5.47 to inf); Yu et al., The Super Weight,
  arXiv 2411.07191 (§1 to 3; OLMo-1B layer 1 `down_proj` [1764, 1710] and [1764, 8041]). Pass 3 §A.
- **M8, proposal 6: a written detector neuron in a quiet neuron, as one tool and one worked example.** At the `del_word` edit row: gate
  rows from a probe separating edit rows from copied rows at the MLP input, up rows from a context probe, the down column from the mean
  gradient of B4's margin at the edit row; placed in the quietest neurons of the chosen layer, with the sign rule checked. Offline check:
  it fires on held-out `del_word` edit rows and stays silent on copied rows, ordinary text, the last prompt row and other tasks' edit
  rows. References: Huang et al., Transformer-Patcher, arXiv 2301.09785 (§1 to 5.1); Uhlemann (NeoCortex), "Knowing Is Not Committing"
  v0.3, https://github.com/NeoCortex0815/knowing-is-not-committing (§3.6 to 3.8, §8); Abbas, weightsmith,
  https://github.com/adeeb10abbas/weightsmith (README, `study/results/ctrl/README.md`). Pass 3 §C, §D.

The budget under v2.7 (`SPEC.md` §16): about 158.6 L40S GPU-h, 180.2 to 193.4 billed instance-hours against the ceiling of 200 (198.2 to 212.8 with the 10% rerun reserve), and $193 to $284 of API tokens against the soft ceiling of $400 (hard ceiling $600, 2026-11-08); all assumed, measured by the round jobs. v2.7 adds 1.2 GPU-h to v2.6's 157.4: the three reads before A1, and each random comparison read both unscaled and dosed.

The text from here down is the handoff of 2026-11-07, with its step list kept as written; §0 above supersedes its order.

**The engineering is ready except one launcher change, and no round has run.** The next agent does three things in order. First, build the renewal that replaces fixed job budgets (step 1). Second, finish the rehearsal on the miniature item-set folder (step 2). Third, start the research at the preliminary measurements L4 to L6 and pre-registration 1 (step 3).

The session that wrote this ran with transcript saving off and cannot be resumed. Everything it knew that matters is in this file, the files it points to, git, and S3.
