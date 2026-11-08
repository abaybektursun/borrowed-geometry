# BYTEGRAFT frame v4, 2026-11-05 (idea stage, nothing run, nothing committed)

Synthesis of `LIT_bytes.md`, `LIT_surgery.md`, `BRAINSTORM_design.md` and `BRAINSTORM_attack.md`. This is a direction, not a
pre-registration. Thresholds here are proposals. `IDEAS.md` holds the live list of 99 ideas, newest on top.

**Answer.** Run a check of about 5 GPU-h and 0 LLM tokens first. Then point the LLM editor at the Bolmo split: one byte model
that keeps Bolmo's CUTE and Olmo 3's math, on shared neuron indices. Keep H-Net's own boundaries as a second program only
if the check shows H-Net holds something the recipient lacks.

## 1. Decision (user, 2026-11-05)

"We're not really banning anything. We just want high leverage and what will truly work the best." Weight-space
programming is the orientation, because it is the most novel and most promising direction and should be exploited while
it is new. The LLM is the editor. Every tool is open to it. Any new way of connecting networks or skills goes on the list.

Second decision, same day: "do not just set up yourself for not to lose, but play to actually win." Weight-space programming
will most likely not work at the start, so the project iterates on and combines many ideas, stays open-minded, and always
improves. Combining direct weight editing with gradient coherence is named as one example. `SPEC.md` is being rewritten to this shape.

Mindset (user, same day): positive, problem-solving, optimistic and explorative. "Learn from everything. Everything is a
lesson." If something did not work, figure out why with a smile. Let every experiment and result teach and guide us. "But
NEVER introduce 'not possible' attitude." Every result is written as what we tried, what happened, what it taught us, and what
we try next. Results are scoped to the size, budget and methods tried so far, so they read "not yet", never "not possible".

Program rule (user, same day): "If it didn't work we figure out why and try until it works!" No result ends the program.
Every shortfall gets a diagnosis, and the next round tests that diagnosis.

Data rule (user, same day): "must capture all the experiment data so we can analyze deep." Every entry saves enough to
diagnose it later without rerunning it. `SPEC.md` holds the data contract.

The target changed the same day to idea I9, the smallest patch that carries a real skill. Sections 2 to 9 below describe the
earlier Bolmo-split target and are kept as history.

## 2. What the evidence says

Numbers below were checked by the coordinator at the source, except where marked.

1. **The frontier is open.** No LLM-driven edit or merge across two different models was found. The post lists it under
   future directions. The only LLM-written addition is 27 of 30 facts in Qwen3.5-0.8B, one run, ridge-fitted, not a skill
   (`LIT_surgery.md` §8.5, §8.6; agent's read, not rechecked).
2. **H-Net is a weak donor on general tasks.** On Bolmo Table 2 it scores 52.5 and 53.2 against 58.3 for OLMo 2 1B, and CUTE
   17.4 and 24.2 against 27.5. Its remaining gains are Chinese and bytes per main-network step. Large token models beat it
   on perturbed text (`BRAINSTORM_design.md`, Named gaps, finding 4; protocols differ).
3. **Bytes are not the main source of the character skill.** CUTE: Olmo 3 56.9, Olmo 3 continued on Bolmo's data 72.9, Bolmo
   78.6 (Table 4). The byte margin is 5.7 points.
4. **A real two-skill gap exists on one index.** Bolmo 7B against Olmo 3: CUTE 78.6 and 56.9, Math 48.9 and 55.3, GSM8K 68.0
   and 73.1, MATH 29.8 and 37.5 (Tables 1, 4). Token continued training also loses math (49.8), so the loss comes with the
   training, not the bytes. Both agents reached this target independently.
5. **Our saved activation sets do not cover Bolmo.** They are at `T_15` = `stage1-step1413814`. `main` equals `stage3-step11921` by shard hash,
   and differs from `T_15` (checked). Neuron indices transfer; activations and labels need a check.
6. **Bits per byte is the wrong primary.** The released Qwen edit raises mean NLL by 0.0084 nats per token on ordinary text
   (`instruments/results/e2/verdict_e2.json`, checked). The famous success would count as a loss.
7. **One neuron does nothing measurable here.** The working unit is a population of 64 or more columns per layer
   (`BRAINSTORM_attack.md` Q5).

## 3. Architect's view: what can move depends on what is shared

| shared between the two models | what can move | what the LLM does | ideas |
|---|---|---|---|
| neuron indices | weight deltas, or parts of them | selects which part | A1, A2, D1, D9, S6 |
| family, not size | a recipe, rewritten in the recipient's coordinates | reads a circuit, rebuilds it | S7, S8, D10, A12 |
| only the text | behavior: outputs as targets, a parse, a run-time mix | builds a new circuit or parse | S5, S1, D2, D3, A4 |

This is the difficulty ladder (I7): each step loses a shared coordinate. Byte to token sits on the last row unless the pair
shares a body, which is why Bolmo is the bridge. The user's correlation idea has two forms here. On one index, D5 reads
interface error per neuron at the same token ends. On different models, S13 aligns on shared byte spans.

## 4. Goal and primary

Primary: **held-out skill gain per GPU-h, against the best no-LLM baseline at equal compute, on a named skill, with a paired
interval and a retained-skill battery as a guard.** Bits per byte is reported by text class, as a secondary.

Three outcomes can occur, and each is a result. A no-LLM baseline wins. The LLM wins through its tools. The LLM wins with
weights open over weights hidden, which would mean weight-space programming added something new.

## 5. Arms for each step

| group | arm | answers |
|---|---|---|
| static | better parent at its best setting, per skill | the reference; catches settings effects |
| static | donor returned as output | catches an edit that only copies the donor |
| static | logistic mix of both models (A4) | is a merge better than running both |
| scripted | global and per-layer interpolation of the delta (A1) | does the task need an editor at all |
| scripted | published recipe run as a script | what known methods reach |
| scripted | tool-mix replay with no reasoning (A9) | did reasoning beat sampling the same calls |
| LLM | weights open | the main arm |
| LLM | weights hidden (A10) | does reading and writing weights add anything: the direct test of this direction |
| LLM | shuffled donor (A8), no donor | did the donor's content cause the gain |
| comparison | same mask with shuffled values; negated edit | replaces the norm-matched random edit, which a no-op can beat |

## 6. Scorer

- Entry point `next_byte_dist(prefix)`, plus an arithmetic-coding round trip on a sample. This replaces `score(text)`, which
  sees the future and need not be normalized. One code-length definition on both sides, with Bolmo's boundary term charged.
- Held-out text is disjoint from both parents' training data, out of reach of the kernel, with no network except the LLM
  endpoint. CUTE is scored on fresh words, since its test words are public.
- Identity pair, a positive control, and registered failing inputs, including a program that peeks and one that returns a
  constant. Final program replays from base weights. One right and one wrong sample saved per arm.
- Headline is the median over all runs, or the run chosen on the dev split. Never the best run.
- Prompt hash fixed before the runs. Every prompt version and trial counts against the budget. Program cost reported in GFLOPs per byte.

## 7. What the LLM contributed

Five separate quantities, never one number: tool share of gain by group rollback; policy value (LLM minus replay);
weight-access value (open minus hidden); understanding (forecast against realized change per step, A11); generality (scripted
replay on a held-out pair, A12). A count of tool calls is not attribution.

## 8. Order of work

**Check 0, body identity.** About 0.5 CPU instance-hours. Compare Bolmo Stage 1's 352 body tensors with `main`, `stage2-step47684`
and `T_15` after a cast. Failing inputs: `T_15` must fail if `main` passes, and two swapped layers must fail.

**Check 1, headroom.** One job, about 5 GPU-h in total (estimate), 0 LLM tokens. Weights must be seeded to S3 first.

| read | question | outcome that changes the plan |
|---|---|---|
| A, body by interface on 1B and 7B (`bytegraft_where`) | does Stage 2's skill work in a token shell | D at or above 15: token recipients open. D at or below 5: stay in the byte shell |
| B, H-Net parse against canonical and random | do H-Net's boundaries hold anything a token body can use | not below random: P3 ends |
| C, mix room on five text classes (A4) | does H-Net hold anything the recipient lacks | H-Net adds no more than Bolmo-1B on every class: I0, I4 and the boundary swap stop |
| D, global and per-layer interpolation of Stage 2's delta | does the two-skill merge need an editor | one interpolation reaches both scores: no room, change the target |

**Program 1, the Bolmo split (A1, D1, P1).** Rehearse on the 1B pair, CUTE 28.8 to 60.0, then 7B. Start with 4 runs per LLM arm;
stop if none beats the better parent; extend to 8 if any does. Budget readout by snapshots of the patch taken inside runs (A14). The
slope readout across separate budgets is dropped: about 2,400 GPU-h at n = 8 on O7.

**Program 2, H-Net's own boundaries (P2, P3).** Runs only if Reads B and C pass. P3 costs about 8 GPU-h and needs no weight
graft: H-Net's boundaries constrain the parse of any token decoder. P2 puts them inside Bolmo, with rate-matched BPE merges
as the control. Bolmo's numbers go against it: boundary accuracy 96.0 gives average 42.5 against 58.0 with oracle boundaries.

**Parked.** I6 (π0) waits for NEURONLINEAGE S2. I5 (Gemma siblings) is replaced by P4 (RL-Zero Math, Code and IF), which has no
weights behind an access request and a trained comparator; it runs if the delta sum leaves room. A new H-Net with public weights reopens I0;
Cartesia writes that it plans to release its 3.67B model.

## 9. Cost, and one disagreement

| stage | GPU-h | LLM tokens |
|---|---|---|
| Check 0 | 0 (0.5 CPU instance-h) | 0 |
| Check 1 | about 5 | 0 |
| Program 1 rehearsal, 3 LLM arms at 4 runs | 24 to 96 | 60M to 250M input, 1.8M to 2.7M output |
| Program 1 at 8 runs on 1B | 45 to 192 | twice that |

All are estimates. The range is a real disagreement. The design agent assumes a dev read of 300 items takes seconds. The
attack agent assumes a 10 MB scoring pass at 0.04 GPU-h. Pass size decides, and a pilot in the first editor run settles it.
At HomoHabilis's rate one run is about $12 of LLM tokens on that run's model. The editor model is not chosen; it is verified
before any code.

## 10. Open

- Which editor model, and the LLM spend ceiling. These are the user's.
- H-Net weights have no license field. Its `.pt` files are pickles, so they run on an instance only.
- Olmo-3, OLMo-2, Bolmo and H-Net are not in the S3 weight cache. Bolmo needs `xlstm==2.0.4` and Python 3.11 or later.
- Whether Bolmo-1B-Stage1 itself scores 28.8. Table 3's row may come from a sweep run.
- Whether fresh-word CUTE is harder than the published set. References are rescored on it.
- This frame has not been reviewed by a second model. The attack agent's B1 to B7 are addressed as follows: B1 §4, B2 §5 and
  §7, B3 §2 item 5 and idea I8, B4 §6, B5 §8 and §9, B6 §6 and §8 (each rule still needs pre-registered lines at spec time), B7 §5.

## Files

`IDEAS.md` live idea list. `LIT_bytes.md` and `LIT_surgery.md` literature with read levels. `BRAINSTORM_design.md` programs, gaps,
ladder, first run. `BRAINSTORM_attack.md` facts, false successes, power, repo predictions, attribution.
