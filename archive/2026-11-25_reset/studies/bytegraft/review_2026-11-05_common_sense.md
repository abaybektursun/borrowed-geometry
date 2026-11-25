# BYTEGRAFT: common-sense review, 2026-11-05

An outside reader's view, for a team about to press go. Nothing was run, no weights were read and no job was launched. Tags: [computed] is arithmetic on the spec's numbers or on local word lists. [estimate] is my guess. Arithmetic scripts: `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/commonsense/`.

**Answer.** The goal is worth chasing and the plan can reach it. The biggest gap: 16 predictions, about 8,800 lines of code and 0 observations. About 1 GPU-h × `f` of looking first, about $5, could change round 1.

**Read this first.** Of the 888 published test words of length 4 to 14, 882 are a single Dolma2 token. Of the 26,036 fresh pool words, 104 are [computed]. The "fresh word" score and the published score may be two different tasks (§5, R1).

## 1. The program in five sentences

1. Two versions of one language model exist: one can spell and edit letters, one mostly cannot, and a long training run that changed all 1.47 billion numbers separates them.
2. We want the smallest set of changed numbers that gives the weaker model that skill.
3. An LLM gets the weights, the code and short training runs, and writes a patch.
4. Every patch is scored on one fixed test of letter tasks on unseen words, with other skills checked, against the best script at the same size.
5. If that works, we carry the patch to a related model and repeat on a second skill.

It gets hard at sentence 4. "LLM plus `fit` beats script plus `fit`, at a cap set by the scripts' own curve" takes a paragraph to say. It also gets hard at "unseen words", because of R1.

## 2. Back of the envelope

### What Stage 2 taught

| quantity | value [computed] |
|---|---|
| CUTE-style documents seen, if sampling is proportional | 648,900 of 2,849,928 |
| per task, 19 tasks | 34,150 |
| per training batch | 4.3 documents, in each of 150,000 steps |
| text | 55 MB, about 85 bytes per document |
| character-task exposures per real training word | 1.6 on average, 84% seen at least once |
| character-task exposures per published test word | 0: the paper and the overlap count agree |

0.044% sounds tiny. But 34,000 examples per task is a lot for a one-line rule. And 1.6 exposures at a peak learning rate of 2.6e-5 is a poor way to memorize a spelling [estimate]. So F most likely learned a general procedure, not a word list.

### How many bits is the skill?

| object | bits | F32 numbers at 32 bits each | at 0.1 to 1 bit per number [estimate] |
|---|---|---|---|
| 12 rules plus 26 letters | about 2,000 [estimate] | 60 | 2,000 to 20,000 |
| 150,000 spellings as a table | 5.1M raw, 2.2M at 2 bits per letter [computed] | 160,000 | 2M to 50M |

| size landmark | stored numbers [computed] |
|---|---|
| rank 8 on one `gate_proj` | 8.2 × 10⁴ |
| 64 neurons in one layer, the working unit in FRAME §2 item 7 | 3.9 × 10⁵ |
| ReasonMaxxer's 0.04%, applied to this model | 5.9 × 10⁵ |
| 64 neurons in each of 16 layers | 6.3 × 10⁶ |
| the whole local decoder | 1.4 × 10⁸ |

**10⁵ to 10⁷ is a sensible range.** The low end is procedure-sized, and the high end could hold a word table. Size is evidence in itself: at a realistic 0.1 to 1 bit per number, a 10⁵ patch holds at most 0.1 Mbit, far under any word table. One more thought: S's decoder already writes any word byte by byte. The missing piece may be how information moves between positions, not a table, so read 10⁴ as well [estimate].

### What fits in one run

`f` cancels in these counts, since the budget is 7,200 × `f` seconds and every cost scales by `f`. Only billed hours change.

| action | H100-rate seconds | count in one budget [computed] |
|---|---|---|
| `dev`, 1,200 items | 72, or 169 if decode is 125 bytes/s | 100, or 43 |
| 400-item screen | 24 | 300 |
| 5M-token fit | 180 | 40 |
| fit plus full `dev` | 252 | 29, or 21 |

250 turns gives 29 s of compute per turn, plus about 40 s of LLM time. One run is about 7 instance-hours at `f` = 2.4 [computed]. "Both signs, two doses" makes one idea 4 reads, so one run tests about 10 to 25 ideas properly [estimate]. HomoHabilis Exp 9 v2 used 30 passes, 149 code runs and 180 turns, so the budget matches the closest published LLM edit. That edit wrote facts, not a procedure. The budget is enough for real attempts, and small for a search.

The same budget gives class `N` about 200M tokens of fit, 11.6 times all the CUTE text in Stage 2 [computed]. Values will not be scarce on either side. The LLM's room is in where to edit and in what shape.

**The numbers I trust least.** First, the fit rate. 99.7M tokens per GPU-h comes from long training sequences, and `fit` runs short documents, padded to 64, in equal-patch batches, with a teacher forward. It may be several times slower [estimate]. J0b reads it, and everything above scales with it. Second, turn latency. `NOTES_harness.md` says no Opus API row exists anywhere in the repo, so turn time and refusal rate are unknown.

**Spare hours.** The 200-hour ceiling holds up to `f` = 2.42 to 2.59 [computed], with no rerun of anything. At the guessed `f` of 2.4, the first set of rounds has 1 to 13 spare hours. The repo's own rule says bugs happen very often.

### Few causes, or broad drift?

Probably both, and that matters. The gain likely has few causes. Δ is broad drift.

- **Few causes.** The paper says: "We observed that byte-level models otherwise do not acquire this knowledge through our short training schedule." A token model on the same mix gained 19.9 CUTE points at 7B (54.7 to 74.6). One Nature peer reviewer asked for an ablation that removes this data. None was published.
- **Broad drift.** AdamW decay alone shrinks body weights by about 18% and local weights by about 32% over the schedule, before gradients pull back [computed from the LR schedule]. Noise adds about 6e-3 per weight [estimate]. More than 99.9% of the text had nothing to do with letters.
- **What follows.** Top ‖Δ(n)‖ will favour large weights and noisy neurons. A weak curve of accuracy against neurons kept would then say little about patch size. Rank on Δ with J0a's −cS removed. F′ is likely a much better donor than F.
- **What the 0.044% means.** The absolute count taught the skill, not the share. So the skill's signal is a small part of Δ, and it should be easy to find with the right data.
- **What would refute "few causes".** F′ reaches under a third of the gap, on both prompt formats (R6).

## 3. The obvious questions

**"Why would an LLM beat gradient descent at this?"** At setting values it will not, and it need not, because `fit` is in its toolbox. It can win at choosing where to edit, choosing the shape of an edit, reading failures, and finding edits a gradient does not reach. The record is thin: strong on diagnosis and structure design, level with scripts on repeat searches. Y13 at 0.25 looks honest. *Stronger answer:* test that one claim alone. The LLM names 5 supports at a cap, and one script fits them and 5 scripted supports with the same recipe. This costs 1 LLM run and about 0.7 GPU-h, and it removes most run variance from the read.

**"If a short training run on CUTE data gets it, what have we learned?"** That the skill is cheap to acquire. That is the ablation the Nature reviewer asked for, run in the other direction. It also gives us a clean donor. The question moves from "can a patch carry it" to "how few numbers must move, at what cost to other skills". *Stronger answer:* print dense F′ as a row on every table: gain, retained scores, numbers moved. A patch then has a concrete win: same gain, fewer side effects.

**"Is a smaller patch useful to anyone?"** Not for storage: 40 MB against 6 GB is nobody's problem. It is useful as a measurement of where a skill lives and an upper limit on its complexity, as an edit with fewer side effects, and as an object small enough to read. *Stronger answer:* pair size with something a user feels: retained scores against dense F′, carry to another model, or two patches applied together with no loss.

**"What would you tell a friend this proves if it works?"** "A file of about 4 MB gives a 1.5B model a letter skill on words it never saw, with no loss on anything we checked. An LLM found a smaller one than our pre-registered scripts did." That does not show the LLM understands the network. *Stronger answer:* show three things beside it. Forecast error beats a regression on patch features. The recipe replays with no LLM on a second pair, `Bolmo-7B-Stage1` to `Bolmo-7B`. A one-page account of the patch predicts which items it fixes, before they are read.

## 4. The simplest thing not yet tried

**Inspect outputs before you measure.** Round 1 is 11.5 GPU-h × `f`, about 28 hours at `f` = 2.4. These reads take about 1 GPU-h × `f` on one instance. They use published words and word lists kept out of `dev`, `check` and `sealed`, so nothing pre-registered is at risk. Core's code covers most of them.

| # | read | GPU-h × f | what it could change |
|---|---|---|---|
| L1 | 20 printed outputs per task, S and F, `decode` and `fold`, on published words, with the per-task table | 0.05 | where the points really are, and how S fails: first letter, or a late position |
| L2 | **Token split.** `train_words`, ranks 10,000 to 40,000, length 5 to 9: 6,248 single-token words against 6,248 multi-token words matched on length [computed]. Same exposure, same frequency band. 300 a side, 3 tasks, S and F | 0.06 | whether fresh words measure the same skill. A free preview of Y9: if S does better on multi-token words, letters reaching the body help |
| L3 | **Rank cutoff.** Training covers every word of ranks 1,069 to 151,701, and no word after [computed]. Dictionary words within 20,000 ranks either side: 4,642 and 4,100, frequency within about 25%, same length, 2.37 and 2.40 tokens. 500 a side, 3 tasks. F is the read and S the control, which should show no step. Skip length 4 and log the words as spent | 0.10 | a matched, direct read of whether seeing a word in training mattered |
| L4 | F′ curve: dense fit, scored at 0.1M, 1M, 5M and 17M tokens | 0.27 | how cheap the skill is; the baseline for every patch |
| L5 | Same fit at 5M, trainable part restricted: body only, decoder plus head only, encoder only | 0.21 | where the skill can be learned. More direct than a swap of co-adapted parts, and it decides how W2 transfers the patch |
| L6 | One masked fit on top-gradient support at 10⁴, 10⁵, 10⁶ and 10⁷ | 0.30 | S50 before anything is pre-registered |

L1 to L4 take about an hour at `f` = 2.4. All six take about 2.4 hours, about $5 [computed, at the assumed fit rate].

**Why L6 matters most for the plan.** Stage A has no fits, and stage B's patch sizes follow stage A. Partial Δ with no fit may reach half the gap only near 10⁸, while a fit may reach it at 10⁶. Stage B would then run only at 3.16 × 10⁷ and 10⁸ (closure review M6). S50 would land very large, and the LLM would work at a size where reading a patch means little. Run a coarse fit sweep regardless of stage A.

**One live editor test run, early.** ENGINEERING's T3 has a short real LLM run at the end. Run it right after L1 to L6, on throwaway words, and read it as science. Ask: why does S fail, and what would you change? It costs about $15 from a credit that may expire, and it settles the open items in `NOTES_harness.md` §4: first live call, turn latency, refusals.

## 5. Silly risks

| # | risk | why it is real here | one-line check |
|---|---|---|---|
| R1 | **The test set is a different task** | S was trained to recover the token model's behaviour [source]. Published words: 99.3% single token, 1.01 tokens per word. Fresh words: 0.4%, 2.45 tokens per word, about 2.0 to 2.5 at equal length [computed; tokens per word by greedy match on the vocab, BPE merges not used]. Short fragments may be easy to spell. S may score higher on fresh words, and gap_f may shrink for this reason alone. It could also go the other way | L2. Then report every character score split by token count. If the split is real, add a single-token stratum from the 16,512 single-token dictionary words in `train_words`, filtered out of D_c |
| R2 | **The rote label is misread** | §8's gap table reads "gap_p at least twice gap_f" as rote spelling of listed words. Published words have 0 exposures in CUTE-style data, so that contrast is word frequency and token count. A rote track could be funded on a wrong reading | Replace that row's reading with L2 and L3 first |
| R3 | **`fold` leaks the whole answer on Yes/No** | `fold` reads one bit of its target, and `contains_char` and `contains_word` have one-bit answers. Part of 26.2 and 57.2 may be this bit [inference] | Per-task `fold` against `decode`, in L1 |
| R4 | **The gap is not 31** | 31 is 14 tasks, `fold`, published words. The results table is 12 tasks, `decode`, fresh words | Stop writing 31 until round 1 reads it |
| R5 | **S behaves oddly in free generation** | Prefill parses by predictor and decode parses by head. Stage 2 trained that join for F. S has had no such step [inference]. A `decode` gain may be parse repair | `stop` counts and `joint` bits per byte, S against F, on 24 ordinary passages |
| R6 | **Training prompts do not match test prompts** | `bytegraft_fit.py` reads lone zero-shot `Question: ...\nAnswer:` documents from position 0. Test is 4-shot, no `Question:`, about 370 bytes long. Stage 2 saw these documents inside 4,096-token sequences [inference]. A low F′ may only mean format | Score F′ on zero-shot and 4-shot, and add one fit arm on 4-shot prompts from `train_words` |
| R7 | **Wrong model** | G-CUTE checks F only. S's 26.2 is reported, was read by eye from a JPG, and its link to this checkpoint is not established | Hold S to the same 3 SE line, or stop and look |
| R8 | **Free points** | Yes/No at chance gives 8.3 points of C (`NOTES_core.md` P6 agrees), and echo on `del_char` gives 1.6. About 10 points come free to any model that follows the format | Print C with both tasks adjusted, beside C |
| R9 | **A "character skill" gained on word tasks** | 5 of the 12 tasks edit words in sentences, not letters | Print character mean and word mean on every row |
| R10 | **State leak between items in `decode`** | A leak makes scores depend on item order. G-IDENT tests `joint` after `decode`, not `decode` after `decode` | Run 50 items in two orders; outputs must match byte for byte |
| R11 | **Money** | §16 says three keys and $600. `ANTHROPIC_KEYS.md` says two keys and $380.18, with key 2 unverified. The spec's figure may be newer, but I found no record of it. If key 1 lapses unused, the first set of rounds has at most $191 against a $225 ceiling | Read both Console pages by hand today |

## 6. Is the plan too heavy?

One day produced 8,650 lines of study text including 5 reviews, 8,800 lines of code, and about 100 named rules and reads: 8 checks, 8 W1 conditions, 6 stamps, 6 scorers, 7 guards, 11 cause tags, 16 predictions, 17 threats and more [computed]. None of the code has run on an instance. Agents wrote it in about an hour, so code is cheap now. The scarce things are the user's attention and the number of things that can be wrong at once.

**The strongest fact here:** after 5 reviews, about one hour of coding found 20 more spec problems (`NOTES_core.md` P1 to P11, `NOTES_harness.md` S1 to S9). Contact finds what reading does not. First contact with the real model will find more.

**Keep.** §0, the scoreboard, fresh `check`, the data contract, the sample check, the round 0 checks. These protect every lesson.

**Move later, with no loss.**
- `hnetroom` out of round 1. It needs its own venv, a source build and pickle files, it costs 3.6 instance-hours at `f` = 2.4, and no W1 read depends on it.
- Notes-withheld arms in the first set of rounds. At 2 against 2 they can show very little, and §1.1 C8 already says access ablations come after something works.
- The bucket half of G-SEAL, until a candidate exists to score on the held-out set. The J0c probe currently reads as failed with no bucket, so split the check.
- `R-BAR`, `RECALLED`, `HINTED` and `TOOLS`: keep the logged data, compute them once a W1 candidate exists.

**Relabel one stamp.** `METHOD`, U ≤ 1 at 4 against 4, fires 24% of the time at a 1 SD effect, 66% at 2 SD and 93% at 3 SD [computed by simulation; 2.8% at 0]. Room above P0 is about 8 to 15 points at a gap of 31. If runs from P0 differ by 5 points, this stamp will rarely fire. Report it as a description of the runs, not as a test.

**Fallback if J0c stalls.** Take `check` out of the run. Editors validate on held-out `train_words`, and the scorer reads the last commit afterwards on another instance. This removes pausing the kernel while the scorer runs, the memory scan and T17.

**Add.** L1 to L6. The fit sweep in stage B. The token-count split. A dense F′ row. A rerun reserve of 10% of billed hours: dropping the exploratory run from S, one round 5 run with its `N` seconds, and `hnetroom` frees about 23 hours at `f` = 2.4 [computed].

**Is process crowding out science?** It is a real risk, and an early one. A further review will add rules, and rules written with no data aim at imagined failures. A plain habit: no new rule until the first number is in hand. After that, each new rule names the observation that required it.

## 7. Sequence and timing

| order | step | instance-hours at `f` = 2.4 | why here |
|---|---|---|---|
| 1 | Read both Console balances | 0 | it decides how hard the 15 Nov date really is |
| 2 | Substrate for weights, venv and API key only | see §13.1 | the rest can follow |
| 3 | J0a: S body against O, Δ structure, on CPU | 0.25 | tiny, and W2 depends on it |
| 4 | J0b: load, rates, `f` | 2.4 | every budget depends on it |
| 5 | L1 to L3 | 0.5 | the first look at real outputs |
| 6 | L4 to L6 | 1.9 | the first real fits; rewrite stage B from them |
| 7 | Live editor test run on throwaway words | about 3 | tests the central assumption with key 1's credit |
| 8 | J0c, pre-registration 1, rest of round 1, pre-registration 2, round 2, round 3 | per spec | now built on numbers |

**Dates.** Rounds 0 to 4 are about 150 instance-hours at `f` = 2.4 [computed]. With the 2 free instances critic v2 N12 implies, that is about 75 hours of continuous running, so 15 Nov works with some slack if round 0 starts within 3 days. Key 1's $189.40 buys 10 to 13 runs, and the plan needs 8 by then. If the date slips and key 2 holds, about $190 remains against a need of $154 to $209 for the first set of rounds. So the date is worth aiming at, but it is $189, and worth less than a broken instrument in round 3.

**First result I want in hand:** the per-task table for S and F, by `fold` and `decode`, split by token count, with 20 real outputs per task. **Second:** the F′ curve.

## 8. The win

**The one sentence.** "A file of about 1 million numbers, 0.07% of the model, adds a letter skill on words the model never saw, with no loss elsewhere. An LLM reading the weights found it, and it is smaller than any script found."

**Who would care.** People who study where skills live in networks. Model-editing researchers. Ai2 and other byte-model builders. Anyone working on automated research. One honest limit: a Nature reviewer called these tasks "somewhat synthetic", so EXECUTE, `_rand` and W3 matter for reach.

**Is W1 the right first win?** It is the right headline and a hard first step. It needs a win over a strong comparison, with 8 conditions passing at once, at the spec's own 0.25 for the first set of rounds. If the first set of rounds finds a remarkable patch and D does not clear its level, that patch has no step in the list of wins.

**Add W0 below it: the smallest patch known to add this skill, by any method, on held-out items, with the `SKILL` stamp, and with retained scores beside dense F′.** It costs nothing extra, since the shortlist already reads the `N` and `L` picks on `sealed`. It is novel by the spec's own search. It saves the frontier result, and W1 then builds on it. The goal stays where it is, and the odds of a strong first result go up.

## 9. One piece of advice

Spend the first GPU hour inspecting outputs, not measuring: print what S and F actually write on one-token and multi-token words, then run one CUTE-only fit, and let those numbers rewrite the plan before anything is pre-registered.

## After reading the earlier reviews

I read them after the first draft. **Already covered there:** `fold` and `decode` as different events, F′ (critic v2 P2), forced parse (P1), chance adjustment on Yes/No, quota and date (N12). Critic v2 also says a rare word reaches S's body as a few patches. **New here:** the token-count numbers and the contrast with the published set, R2, the rank-cutoff read, weight decay inside Δ, part-restricted fits, the fit sweep that ignores stage A, W0, and the weight of the process.

**One disagreement.** Critic v2 says cheaper reads leave D about where it was. That is fair for D. L1 to L6 aim at something else: not building 5 rounds on a wrong number. **Changed after reading the notes and sources:** one peer reviewer, not several; the authors' own sentence added; L2 fully matched; S added as the control in L3; `repeat` dropped from my cut list, since the validator already refuses it until J5a.
