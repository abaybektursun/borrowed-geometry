# BYTEGRAFT critic, SPEC.md v1.0 and the new target, 2026-11-05

Reviewer: Opus 5.5, independent critic. Nothing was launched. SPEC.md was not edited.
Scope: `SPEC.md` v1.0, read in full, plus the coordinator's message of the same day. That message changes the target to the
smallest weight patch that carries one real skill: step 1 is Bolmo-1B-Stage1 to Bolmo-1B on CUTE, step 2 is Olmo-3-1025-7B to
Olmo-3-7B-RL-Zero-IF on IFEval. The output is a patch with a size cap, and arms compare skill gained at equal patch size. J and
math scoring leave the primary. No v2 text exists yet, so T-findings attack the target as relayed.

Limits. The J work was cut short on that message. GO and LLM-NO-GAIN were not simulated end to end. Simulations are normal
approximations in `.../scratchpad/critic_bg/sim.py`, output in `sim_out.txt` beside it. Run SD, weight SD and `f` are assumptions,
and each is named where used. Parent-file numbers were not rechecked at source. Code facts were read as text from
`scratchpad/bolmo_research/hf/allenai_Bolmo-1B/modeling_bolmo.py`.

## Answer in 5 lines

1. The new target measures better: held-out CUTE resolves about 1.4 points on a gap of about 31, while J needed 2.8 on a gap of 6.4. There is no `min` and no 125 bytes/s math read.
2. It is not yet defined: patch size has no unit, so the unit picks the winner, and the cap has no rule, so it can sit where no arm has room.
3. Tighter reads make the arm contrast worse: with identical OPEN and HIDDEN arms and run SD 2, the held-out test gives WEIGHTS-ADD at 0.36, nominal 0.025.
4. OPEN against HIDDEN is not clean: OPEN gets unmetered CPU on weights, and at 1B that is enough to run the model, while HIDDEN gets server-side SVD through `copy` and a capture rule enforced per call only.
5. Count: 21 BLOCKS, 8 NOTES, plus 8 one-line J findings that lapse with J. Cheapest decisive change: set the cap from the scripted curve and start every arm from the scripted patch at that cap, 0 added GPU-h.

## Ranked findings

| ID | rank | finding | where |
|---|---|---|---|
| T1 | BLOCKS | Patch size has no unit, and whether a donor is available at apply time is not stated | new target, §3.6 output |
| T2 | BLOCKS | Cap has no rule, floor, ceiling or cancel branch | new target, §6 |
| T3 | BLOCKS | Masked training on public CUTE data is the best comparison, and "carries" is undefined | new target, §3.5, §3.6 `fit` |
| T4 | BLOCKS | The 31-point gap is unmeasured on the held-out set | new target, §4.2, Y-grid |
| T5 | BLOCKS | With no second skill, the smallest patch finds the cheapest score shortcut | new target, T7 |
| T6 | BLOCKS | The skill may sit in local parts, so a tensor-group swap may set the size | new target, §3.7 |
| T7 | BLOCKS (step 2) | IFEval has no held-out-prompt recipe, an unverified gap, and a tiny non-skill shortcut | new target |
| T8 | BLOCKS | No literature search or already-done audit under the new target's terms | CLAUDE.md, Before any compute 1, 2 |
| C1 | BLOCKS | D_W uses an item-level interval for a claim about arms | §6.6, §7.3 |
| C2 | BLOCKS | OPEN has unmetered CPU on weights; closed-form writes are OPEN-only | §3.6 |
| C3 | BLOCKS | HIDDEN leak surface: `copy` by rank, per-call capture rule, leak audit dropped | §3.6, §5, §7.4, G-HIDE |
| C4 | BLOCKS | Compute parity is claimed but not defined or enforced | §0 question, §3.5, §12 |
| C5 | BLOCKS | `dev` and `check` use different CUTE scorers; `decode` and `token` caps are undefined | §2.1, §6.1, §6.2 |
| C6 | BLOCKS | Primary scope binds scripted arms only, and `decode` parse moves with body edits | §0.1 C3, §3.4, §3.6 |
| C7 | BLOCKS | Pick and value come from one `check` read; candidate counts differ by arm | §6.2, §6.4, §6.5 |
| C8 | BLOCKS | `check` calls are not coherent with the budget or the goal text; commit rule conflicts | §3.6, §6.2, §9.3 |
| C9 | BLOCKS | LLM-NO-GAIN stops with no held-out read; three labels have no action | §1, §6.5, §6.6, §12.3 |
| C10 | BLOCKS | Stamps do not control labels; four hypotheses have no rule | §1, §6.6 |
| C11 | BLOCKS | Lines with no room: deterministic drift, blank failing inputs, 1.0 on noise | §6 |
| C12 | BLOCKS | Runbook stops and human decisions | §9.2, §9.5, §9.6, §12.3 |
| C13 | BLOCKS | Tool specs are incomplete, and gradient mode is unchecked | §3.6, J0b |
| C14 | NOTE | Scripted recipes have gaps; most arms produce no size-capped patch | §3.4 |
| C15 | NOTE, BLOCKS at step 2 if R1 stays | R1 in BF16 rounds most updates away and does not fit | §3.5 |
| C16 | NOTE | Controls are not budgeted; patch guards must rebase to S | §5, §6.6 |
| C17 | NOTE | Saved samples lack probability; "different model" is unnamed | §9.2, §9.6 |
| C18 | NOTE | Costs off by more than 2× | §12 |
| C19 | NOTE | Holm cannot be computed from the written rules | §6.6, §7.2 |
| C20 | NOTE | Goal text contradicts §3.6 and reuses a letter | §9.3 |
| C21 | NOTE | Roster count, candidate count, data filter | §9.4, §12.1, §4.5 |

## Flaws in the new target

### T1. Patch size has no unit. BLOCKS

**Failure inputs, all legal today.**

- Rank-1 edit: issue 4's edit changed 130,188 entries (`LIT_surgery.md` §8.3) from two vectors. It is large by changed entries and tiny by stored numbers.
- Global `0.01·Δ`: tiny in Frobenius norm, 100% of entries.
- B3's 64 group α: 64 numbers if the donor is available at apply time, which reads as a very small patch that holds no skill.

**Effect.** The unit picks the arm. Entry count favors sparse scripted masks. Stored numbers favor low-rank patches. Norm favors a global line. Each gives a different winner on the same data.

**Fix.** Before pre-registration, state:
1. The patch applies to the base alone, with no donor present.
2. Primary unit: F32 values stored in one canonical format, `sparse` or `lowrank`, counted on the realized change after the cast. Changed entries, neurons, Frobenius norm and tensors touched are reported beside it.
3. Registered failing inputs: an over-cap patch by one value is refused; `0.01·Δ` scores as all entries; a patch that names a donor is refused.

### T2. The cap has no rule. BLOCKS

**Failure input.** Cap 10^8 values at 1B: every arm sits near the full gap. Cap 10^3: every arm sits near 0. Either way the contrast cannot fire, which CLAUDE.md Instruments 5 forbids.

**Fix.** Set the cap from control data. Run the scripted curve on a log ladder before any LLM token. S50 is the smallest size where the best scripted arm reaches half of `C(f) − C(s)` on `check`. Fix S50 as the cap before the data is seen.
- Floor: gain 0. Ceiling: full gap. Scripted sits at half, so the contrast has room both ways.
- Cancel branch: if S50 is above 50% of the values, Δ does not compress and the target is reported as such. If S50 is at the smallest patch size, extend the list of sizes once, then report.

### T3. Masked training is the best comparison. BLOCKS

**Failure input.** Stage 2's whole CUTE-style share is about 17M tokens, about 0.17 GPU-h at 1B (`RESEARCH_repair.md` §8, R1). The shard is public. A scripted `fit` on CUTE-style data inside the top-k neurons may reach any cap with no reference to Δ. Y13 already gives `MIX` 0.60.

**Effect.** If a patch is trained, it carries nothing from the donor. "Smallest patch that carries a skill" then means "smallest trainable mask", and LLM wins read as training wins.

**Fix.**
- Add scripted arms at every ladder size: masked `fit` on the top-k neurons by gradient, and ddmin (idea I5).
- State whether a patch must derive from Δ. If not, rename the target "smallest patch that adds a skill".
- Report the share of the patch's change inside Δ's span.

### T4. The gap is unmeasured on the held-out set. BLOCKS

**Failure input.** 26.2 to 57.2 is `fold` on the top 1,000 words, with the batch and path of the published run not established, and `Bolmo-1B-Stage1`'s link to the ED row not established (`RESEARCH_bolmo.md` Q2, Not established). Held-out CUTE is `decode` on fresh rare words, median rank 226,705 against training ranks 1,069 to 151,701 (Q4). If Stage 2 taught rote spellings, the fresh-word gap can be far smaller.

**Effect.** All priors and caps rest on a number from a different object. There is no check for this.

**Fix.** Add G-GAP as the first read, under 1 GPU-h at 1B: `C(f) − C(s)` by `decode` on `check`. Set the line from the paired SE, about 0.96 points. Registered failing input: `f` against `f` reads 0. Below the line, stop step 1 before any patch work.

### T5. The smallest patch finds the cheapest score shortcut. BLOCKS

**Failure inputs.**
- A head bias that raises the space byte after each letter, or one that favors "Yes" on `contains_char`.
- CUTE's 12 tasks share a few output formats, and the mean can rise from one habit.
- Two-skill J guarded against this by accident. A one-skill primary does not. Holter's forced "The" is the published case (`LIT_surgery.md` §8.5).

**Fix.**
- Win requires a lower interval above 0 on at least 10 of 12 tasks, with Yes/No tasks chance-adjusted. Each task has SE about 3.5 on `check` at 200 items, so state the per-task line with that in mind.
- Add a scalar comparison: one logit bias on one head class, size 1 value.
- Held-out readouts not used in selection: EXECUTE and the `_rand` strata.
- Rebase guards to S (C16).

### T6. The skill may sit in local parts. BLOCKS

**Failure input.** At 1B, `lm_head` is 1.06M values, the byte embedding 1.06M, the local decoder 141M, the subword table 205M (`RESEARCH_bolmo.md` Q8). If copying decoder plus head from `f` to `s` gives most of the gap, the size result is a tensor-group swap with no selection in it. X1 and X2 are planned at 7B only.

**Effect.** An LLM or ddmin run spends its budget rediscovering a swap.

**Fix.** Add a 5-part swap read before the ladder: body, decoder, encoder, head plus norm, predictor. Report single-part and leave-one-out gains. Gains may not add, since local parts were fit to their body. Failing input: swap of an empty part equals `s` by hash.

### T7. Step 2 is not ready. BLOCKS for step 2

- **No held-out set.** The public prompts are fixed and no fresh-prompt recipe exists in any parent. The set has about 541 prompts, from memory, not in the study files. If that holds, SE is about 2.1.
- **Unverified gap.** `RESEARCH_bolmo` and `BRAINSTORM_design` say the card holds no table, and that the link from this checkpoint to Bolmo §5.2 is inferred. The RL model may expect a different prompt format, which is the settings effect of issue 4 C3.
- **Non-skill shortcut.** IFEval rewards stopping and format. Beyond Math read the Qwen edit as "a completion signal". One EOS bias may gain many points.
- **Cost.** 7B memory and generation costs return.

**Fix.** Keep step 2 as a separate spec after step 1. It needs a fresh-prompt generator, G-GAP on one prompt format, a scalar EOS comparison and per-instruction-class floors.

### T8. Search and audit were not run for this target. BLOCKS

A grep of `IDEAS.md`, `LIT_surgery.md` and `LIT_bytes.md` for smallest, minimal patch, LoRA extraction and sparse delta found nothing on target. `RESEARCH_repair.md` holds the nearest parts: TSV-C 3% of components, DG-Hard retention r 0.19 to 0.31, AgentPatch q_r 0.25% to 0.75% of neurons, ARM 2% to 3%.

**Fix.** Search under task vector compression, LoRA extraction from a weight difference, sparse fine-tuning, sparse delta, iterative pruning of a task vector, lottery ticket fine-tune, minimal model edit. Redo the already-done audit. Until then, the novelty claim in §0.1 C4 does not transfer.

## Findings that carry over

### C1. D_W answers a question about two programs, not two arms. BLOCKS

§7.3 says no run-level claim is made. H-WEIGHTS is a claim about arms.

**Failure input.** Identical arms, picks by `check`, item-level held-out interval. False rate of `lower(D_W) > 0`, nominal 0.025:

| reads | n | run SD 0 | 0.5 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|---|
| CUTE-size, `check` 0.6, held-out 0.4 | 4 | 0.024 | 0.146 | 0.256 | 0.355 | 0.438 | 0.468 |
| CUTE-size | 8 | 0.025 | 0.141 | 0.239 | 0.336 | 0.429 | 0.462 |
| Math-size, `check` 2.2, held-out 1.0 | 4 | 0.026 | 0.054 | 0.122 | 0.234 | 0.359 | 0.422 |

Run SD on this target is unknown. The published value on another target is about 23. n does not help. WEIGHTS-ADD and BEHAVIOR-SUFFICES are reachable by luck at any n.

**Fix.** WEIGHTS-ADD needs an exact rank test on all runs' scores, as well as the held-out read. At n = 4 that means U ≤ 1, p 0.029. Simulated false rate 0.03. Power 0.41 at difference 3 and run SD 2; 0.80 at difference 5. It costs no compute. D_L may stand as an existence claim, and should be labelled so.

### C2. OPEN has more than values. BLOCKS

- **Unmetered CPU.** "Nothing is forbidden" to the kernel (§3.6), and only GPU-seconds are metered, with 8 h of wall time. OPEN can SVD, fit and run a forward on CPU. §0.1 row C6 ruled out free GPU code for this reason, and the same confound holds on CPU. At 1B weights are 5.9 GB. If torch is in the kernel, a body forward on 8 vCPU is practical, and that is unmetered compute HIDDEN cannot use on weights.
- **Closed-form writes are OPEN-only.** `solve` in the tool table of `RESEARCH_harness.md` C9 was dropped, so ridge on captures reaches weights only through `write`. D_W bundles read, write and closed-form fit.
- **Shared host.** No memory or CPU limit on the kernel. A large read can kill the server or slow metered reads.

**Fix.** List the kernel's packages. Limit it to 2 vCPU and a memory cap in both arms. Report kernel CPU-seconds per arm. Add a typed `solve` to both arms, or remove it by rule. Split `read` from `write`, or state that D_W is the bundle.

### C3. HIDDEN is not hidden. BLOCKS

- **`copy` by singular rank range** runs an SVD of Δ in the server. It gives HIDDEN a weight-derived basis, and under a size cap low rank is the leading tool. The arm is not "behavior access", so BEHAVIOR-SUFFICES misnames it. Answer to check 7: yes, it is a weight read.
- **Capture cap is per call.** 512 neurons per call with no call limit gives all 8,192 neurons at 1B in 16 calls. "Never both sides" is also per call, so one call for inputs and one for outputs on the same items gets both sides. `down_proj` at 1B needs about 8,192 tokens by regression (`RESEARCH_harness.md` C9). G-HIDE's failing input tests one call only.
- **Leak audit dropped.** The audit in `RESEARCH_harness.md` C9 regressed recoverable weights and had a failing input. §7.4's "leak count" is "0 by the gate", so it cannot fail. The top-k logits rule and the no-last-layer rule were dropped too.
- **`fit` returns realized norm** on a chosen mask. Under plain SGD that is a gradient-norm read. The optimizer is not specified.
- **`dose(state, delta, alpha)`.** If `delta` can come from the kernel, HIDDEN has `write`.

**Fix.** Track captures per run, per site, per item set. Refuse a map's second side across calls. Restore the audit, with a two-call failing input and a pre-registered line. Name the arm for what it has, or remove rank masks from it. Make `delta` a server-side id only. Fix the `fit` optimizer to Adam or return no norm.

### C4. "Equal compute" is not defined. BLOCKS

- Scripted arms total 15 GPU-h × `f`. An LLM arm is 12 to 24 metered GPU-h with no `f`. At `f` = 2.4 the scripted total is 36 h against 12.
- R1 is "one LLM run's budget", but J2b's 3 GPU-h covers 3 LRs: 1 h each, a third of one run, a 24th of an n = 8 arm.
- Scripted `check` reads are outside any meter.

**Fix.** Run scripted arms through the same server and meter. State the per-arm total as `n × budget`. Report it in GPU-seconds, as measured, not ×`f`.

### C5. Scorers differ between selection and judgment. BLOCKS

- **`fold` on `dev`, `decode` on `check`.** Failing input: a patch that keeps `fold` but breaks the head's boundary class passes `dev` and fails `check`. `fold` also reads one bit of its target. The LLM's reference table is `fold` while its goal is `decode`.
- **1B changes the trade.** `decode` on 300 CUTE items is about 72 s at the 7B H100 rate, and less at 1B. Use `decode` on `dev`, and keep `fold` for reproduction only.
- **Stop and cap.** `decode`'s "own stop" is not written, and neither are `token`'s cap and stop strings. Byte caps of 512 and 1,024 against a token cap in tokens would differ by a factor of about 4. A cap must be one byte count on both sides.
- **Oracle read.** `generate` takes no `boundary_mask`. Decode boundaries come from the head (`modeling_bolmo.py:1233-1240`, `:1444-1447`). J1a's oracle read is not defined for generated bytes, and T1 of §8 is not wired into any rule.
- **G-CUTE.** Stops on any of 5 models, including `s` and `o`, whose settings are not established. Check only the models in the chain. Report the others.

### C6. Scope is not held. BLOCKS

§3.4 binds scripted arms to `T_body`. §3.6 has no scope. R1 trains all parameters. LLM runs can write the predictor or decoder.

In `decode`, body edits move the parse, since the head sets boundaries. §0.1 row C3's "fixes patches" holds for prefill only. `PARSE-MOVED` reads the predictor, which a body edit cannot change, so it cannot fire on body edits.

**Fix.** Put scope in the write validator, one rule for all arms. Measure head-against-predictor boundary agreement on generated text. Failing input: an edit to the head's boundary classes must move that read.

### C7. Pick and value share one read. BLOCKS

`J_scr` is a max over 10 on `check`, and it is then used as a value for GO and §6.5.

**Failure input.** Equal truth. Expected max in SE units: 1.54 at 10, 1.03 at 4, 1.42 at 8. An LLM best-of-4 beats scripted best-of-10 only 0.29 of the time with no true difference. At n = 8 it is 0.44. The bias runs toward stopping the LLM. On CUTE-size reads the bias is small in points, but the rule still leans one way.

Top-1 per arm on `dev` also drops arms' true best when `dev` and `check` disagree (C5).

**Fix.** Split `check`. Half A picks. Half B gives the value, for every arm. Promote top 3 from large arms.

### C8. `check` is not coherent. BLOCKS

- At 0.63 GPU-h a call, 3 calls cost 6,804 s of 10,800 at `f` = 1, and exceed the budget from `f` = 1.6. One call is 50% of a run at `f` = 2.4. The 1B CUTE read shrinks this, so recompute it, but state whether `check` is metered.
- §3.6 says the goal text states that `check` is limited. §9.3 does not name `check`.
- §6.2 says one `commit` per run. §9.3 says commit whenever. State that the last commit stands.
- The final `check` read of each commit is in no budget.

### C9. The negative exit is not a result. BLOCKS

LLM-NO-GAIN ends the test of the user's direction on `check`, from a biased bar (C7), after 4 runs. §12.3's 50 GPU-h holds no J5. H-LLM's refuting observation is a held-out interval, which never gets read.

§1 has no action for LLM-TIES, SCRIPT-WINS or WEIGHTS-UNRESOLVED. With an LLM-WINS prior of 0.25 given GO, the unactioned labels are the likely ones. By the spec's own grid, P(WEIGHTS-ADD) is about 0.05.

HIDDEN above scripted with OPEN not above gets no label, and §6.5 can stop HIDDEN from running at all.

**Fix.** Always score the best OPEN arm and the scripted pick on the held-out set. Add one action row per label. Add a contrast for HIDDEN against scripted.

### C10. Stamps do not control labels. BLOCKS

§6.6: "Stamps, independent of labels." LLM-WINS can stand with `EDIT-NOT-SPECIFIC`, `REPETITION` or `RETAINED-LOSS`. The `LLM-WINS` row says "First LLM weight-level selection" even under `MIX`, which the spec gives 0.60.

H-ARTIFACT, H-LINE, H-ENTANGLED and H-DATA have refuting observations that no rule computes. No stamp has a failing input. §6.2 dropped the guard from selection (`RESEARCH_repair.md` §8 had it).

**Fix.** Make these checks on the label, each with a failing input. Add one rule per hypothesis, or delete the hypothesis.

### C11. Lines with no room. BLOCKS

- **δ_M and δ_C.** They come from two runs of a scorer G-IDENT requires to be deterministic, so both are 0 and `L_room` is the constant 2.0. This is not a line set on control data. With no true room, `P(max ≥ 2.0)` is 0.62 at 12 candidates and 0.75 at 30 on Math `check`, and at most 0.009 on CUTE `check`. Carry-over fix: use a bootstrap of the paired SE, with a max-over-K correction.
- **G-CAUSAL, G-READ.** Blank failing inputs. The 5-point line is not from control data, and a negative gap is unhandled.
- **`EDIT-NOT-SPECIFIC`.** Its 1.0 line needs rechecking against the read's paired SE. On Math `check` it sits under one SE.
- **§6.3 ceiling.** It triggers a sample check, with no branch after it.
- **"Pilot passes".** Undefined anywhere in §6.
- **Pre-registration order.** §9.2 pre-registers after J1a has read S, X1, X2, F and O on `check`. Those reads decide ROOM and CORNER. Pre-register all formulas at the S0 tag, and fill lines mechanically.

### C12. Runbook stops and human decisions. BLOCKS

- §9.6 says "before the job continues past it". A detached `pg` job cannot pause. Fix: a smoke job exits after its first batch, and the full job runs after the journal entry. For an LLM run, sample at the pilot.
- §9.2 step 5: "Open the pilot's turns. Fix harness once, retag." This is a judgment after pre-registration, and the rule for a changed prompt hash is not stated.
- J3b runs at 1B, which does not test 7B memory. It also has no refs: `s`, `f`, `o` are not read on `dev`, and goal-text reference scores are in no job.
- "Fix once" in G-CUTE and G-MATH does not say what may change.
- §9.1 leaves an either-or on the Opus path. It needs an answer before pre-registration.
- §12.3 "stop and report" reserves nothing for J5. Reserve J5 and J6 first.

### C13. Tools are underspecified. BLOCKS

Unwritten: `score` task list, including any proxy; `fit` data list, optimizer, dtype and mask size cap; `capture` sites; `dose` delta source; the kernel's packages; the 55-minute request cap from `RESEARCH_harness.md` C11, which §3.6 dropped although `ttl: "1h"` depends on it.

**Gradient mode is untested.** `eval()` sets mLSTM `mode` to `inference`, and `train()` sets it to `train` (`modeling_bolmo.py:524-527`). These are different kernels (`mlstm_kernels/torch/backend_module.py:205-207`). Gradients for a body patch flow through the decoder's mLSTM. Whether they flow in `eval()`, and whether `train()` matches the scorer's kernel, is not established. J0b has no gradient smoke and no realized-update audit (CLAUDE.md Instruments 8).

**Batch.** `fit`, B1 and R1 at batch above 1 hit the patch-duplication fault of §2.1, unless patch counts are equal.

### C14. Scripted arms. NOTE

- **Most arms lapse.** B3's α per group, B5, B6, B8 and B9 produce no size-capped patch, so they need rewriting or dropping. B7 lapses as a size arm under T1.
- **B4.** Names no data. `cal` from `RESEARCH_repair.md` does not exist in §4.1. "S-right F-wrong" needs per-item `decode` on `dev`, which §6.2 does not run for math. On CUTE it is well defined: items `f` right, `s` wrong, on `dev`, by `decode`.
- **B1, B2 at 7B.** F32 weights 30.5 GB plus gradients 25.9 GB is 56.4 GB on 48. Step 1 fits. Step 2 needs per-tensor hooks.
- **Rule for 1D norm tensors.** Missing in B2 and B3.
- **B3.** 200 trials in 64 dimensions from start 0.5 is a weak comparison. Start at the best B7 point if it stays.
- **Scripted composition.** No arm composes `copy` then `fit`, though that is the LLM's likely path. Add one.

### C15. R1. NOTE, BLOCKS at step 2 if R1 stays

**BF16 master weights.** Weights N(0, 0.02), an assumption that J0a can replace:

| LR | share of entries that move | realized over intended step |
|---|---|---|
| 1.83e-5 (peak) | 0.30 | 0.39 |
| 5.5e-6 (0.3×) | 0.08 | 0.09 |
| 1.83e-6 (0.1×) | 0.02 | 0.02 |

R1 would lose for an arithmetic reason. Stage 2 stored F32. Test F's low 16 bits in J0a to confirm its master weights were F32.

**Memory.** "30.6 GB in all" omits gradients: 15.3 GB more, so 45.9 GB before activations. `J0b verifies this with 20 steps` runs inside warmup, so it cannot show a rounded-away update.

**Start state.** F cast to BF16 is not F, and no identity control scores it.

**Fit to step 1.** F32 AdamW is about 23.5 GB, so BF16 can go. Run R1 through `fit` so that one stack and one accounting step hold for all arms.

### C16. Controls and guards. NOTE

- S6's 16 subsets on `check` plus shuffled, negated and 5 doses are 23 reads with no budget line.
- J5's 2.6 GPU-h per program holds no guard battery.
- `RETAINED-LOSS` reads from F. Under the new target the base is S, so guards must rebase. Since F is at or above S on nine tasks, a patch has a range to lose in only if it falls below S.

### C17. Provenance gaps. NOTE

- §9.6 saves prompt, parse, prediction and gold, but no probability (CLAUDE.md Instruments 6).
- `RECALLED` and the §9.2 critic need "a different model". The editor is Opus, and subagents are Opus only. Name the orchestrator's model.
- `CLAIMS.md` has no ID scheme.

### C18. Costs. NOTE

Numbers are from §12.

| item | spec | reading |
|---|---|---|
| J6 | 2 GPU-h | 23 `check` reads × 0.63 = 14.5, 7× |
| exit `NO-ROOM` | 12 | holds no J5 refs: about 20 or more |
| exit `SCRIPT-SUFFICES` | 24 | a held-out pick needs at least 3 programs: 32 |
| exit `LLM-NO-GAIN` | 50 | with J5: about 72 |
| J2b | 3 | 9 if each LR gets a run's budget |
| J3a, J3b | 3 | a full pilot alone is 5 |
| `f` | headline at 1 | repo throughput guess 7,000 tokens/s is about 30 KB/s against 72, so `f` is about 2.4. Then n = 4 is about 170 GPU-h, and n = 8 passes the 180 ceiling |

Step 1 removes most of the decode lines. J6, exit costs and the reserve rule carry over.

### C19. Holm. NOTE

§6.6 says Holm over two contrasts. Its rules use plain `lower()` and `upper()` at 95%, and WEIGHTS-ADD is gated on LLM-WINS. That is gatekeeping. State it as gatekeeping, or compute p-values.

### C20. Goal text. NOTE

§3.6 says no hint on Stage 2. §9.3 says "has not had B's last training". Also, `C` is both a model and a function in `M(C)` and `C(p)`. The paths `/weights/{S,F,O}` and `copy` sources do not match aliases A, B, C (T11 of §8).

### C21. Small counts. NOTE

- §12.1 says 323 candidates. The §3.4 table sums to 302.
- §9.4's 22 jobs has "4 reserve runs". n = 8 adds 8.
- §4.5's exact text hash cannot find a test problem inside a FineMath document. Use substring match for any math data, or drop it.

## J-specific findings, one line each, lapse with J

- J1. One CUTE point equals one math point: on a linear frontier the best J is −5.14, a gain of 1.26 over F, and full math at CUTE −6.55 ranks below F.
- J2. M(O) at or below M(F) gives J(F) = 0 and SCRIPT-SUFFICES with no method: there is no check on the gap.
- J3. M(O) has no positive control: G-MATH covers F only, yet every J reads it, and any shift in that path moves every J.
- J4. `min` biases the value at the kink by −0.43 on the held-out set and −0.91 on `check`, and a J-optimal program sits at the kink.
- J5. Math `check` paired SE is 2.22 against a 3.0 GO line and a 1.0 extension line, and `room_J` = 3 needs the LLM at J of about −0.2 for 80% power.
- J6. `J_scr` excludes F, so 4 no-commit runs pass §6.5 when scripted arms fall below F.
- J7. GSM8K has 1,319 test items, so 200 + 1,500 cannot exist; §7.3 grows the held-out set while §9.5 shrinks it at the same trigger, and J1b reads held-out items.
- J8. G-PROXY fails: a perfect proxy passes 0.18 at true range 2, and the shuffled failing input stays below 0.3 only 0.84 of the time.

## Cheaper and more decisive design

**Change.** Scripted arms set the cap. All arms then start from one scripted patch at that cap and compete to raise CUTE with no size increase.

| step | what | GPU-h, estimate at 1B rates |
|---|---|---|
| 1 | S0, G-GAP, 5-part swap | 2 |
| 2 | Scripted curve: 6 log sizes × 3 selectors (top neurons by ‖Δ(n)‖, top singular values, masked `fit`), plus ddmin at S50 | 4 |
| 3 | Fix S50 and the start patch P0 | 0 |
| 4 | OPEN, HIDDEN and scripted continuation (masked `fit` plus swap search), n = 4 each, same GPU-seconds from P0 | 40 with idle, 12 scripted |
| 5 | Held-out read: `s`, `f`, P0, OPEN pick, HIDDEN pick | 2 |

About 60 GPU-h and $112 of tokens, about $250, against $340 at `f` = 1. These are estimates. 1B `decode` speed is unmeasured.

**Why it is more decisive.**
- No GO rule and no LLM-NO-GAIN bar: the start is the same state, and no commit equals P0.
- Size parity and compute parity hold by construction.
- No run spends its budget rediscovering a scripted selection.
- Program pairs share most weights, so item correlation rises: at ρ 0.8 the held-out paired SE is 0.33, against 0.49 at 0.55.

**Loss.** The claim changes from "LLM beats search from scratch" to "LLM adds to the best search at equal size". The start patch may hold an arm in a poor region, though `revert` and `copy` stay available. Run 1 OPEN run from `s` as an exploratory check.

**Cuts with no loss.** B5, B6, B8, B9 and SLERP (no size-capped output). 7B on step 1. The n = 8 extension, unless a rank test needs it. J5 roster 10 to 5. Second scope. The 16-subset rollback, except on a win.

**Single cheapest change.** Define the unit and set the cap at S50: 0 GPU-h, and it removes T1 and T2. Next: add the rank test to WEIGHTS-ADD, 0 GPU-h.

## Ideas found

| id | idea | refuted by |
|---|---|---|
| I1 | **Start from the scripted patch.** Editor and scripted continuation both start at P0, with equal size and GPU-seconds | OPEN continuation does not exceed scripted continuation by rank test |
| I2 | **Forked pairs.** One conversation runs HIDDEN to half budget, then forks into OPEN and HIDDEN continuations from one state. Replay of the message history makes the fork exact | Within-pair SD is no smaller than between-run SD |
| I3 | **Nested caps in one run.** Commits at several caps give one curve per run, read from the log | Commits at a small cap inside a large-cap run differ from true small-cap runs by more than between-run spread |
| I4 | **Group-swap map.** Five-part single and leave-one-out swaps as the first read of where a skill sits | No part alone carries more than the same-size shuffled part |
| I5 | **ddmin on neurons.** Split a working patch, keep the half that holds the gain, repeat. About k log n reads, which 1B `decode` can afford | ddmin's patch is no smaller than top-‖Δ(n)‖ at equal gain |
| I6 | **Learned gate on Δ.** Train a hard-concrete mask on entries or neurons with an L0 penalty, values held at Δ. Gives a donor-derived patch with gradient selection | No gain above top-‖Δ(n)‖ at equal size |
| I7 | **Held-out skill read.** Patch selected on CUTE, read on EXECUTE and `_rand` strings | EXECUTE gain is 0 while CUTE gain is high, which marks the patch as format rather than skill |
| I8 | **Scalar calibration comparison.** One logit bias on one head class as the smallest possible patch | Scalar gain within noise on every task |
