# MECHANICS: which neurons compute things that are not about the text's meaning?

Status: **draft, 2026-11-04 13:05 CST (19:05Z), not frozen.** Freeze tag `mechanics-freeze-1` at the commit after the builder's dry run passes; no forward before it. Parents: the user's hypothesis of 2026-11-04 12:48 CST ("some neurons might be doing computation that is not clearly interpretable as regular language"), the user's instruction of 12:55 CST (keep an open mind; mine for kinds of computation nobody expects), `studies/already-clean/results/RESULTS.md` (41.5 percent of OLMo poles not understood by the explainer test), `studies/instruments/results/RESULTS.md` Results 12 to 14 (the clusterer's jobs are largely marked-token groups), `studies/reuse/results/RESULTS.md` Results 21 to 22 (heads as inputs, unreadable), `studies/instruments/SPEC_instruments.md` §11 (the coordination protocol, reused here). Written by the coordinator (Fable 5.1) for execution by Opus 5.5 subagents. The banned words of the user's order of 2026-09-08 are not used in this document.

## 0. The question and the decision

The audit's explainer, the clusterer and the judge all assume that a neuron's activation tracks something a person can name in language. The user's hypothesis: for some neurons that is false. The neuron computes something the network uses, but the variable it tracks has no name in ordinary language (a repeat, a position, a token piece, a bookkeeping quantity), so a reader sees a mixture and the test says "not understood".

Induction heads are the known case of such a computation at the head level: find where the current token occurred earlier, copy what followed. If MLP neurons read that signal, they fire on repeated sequences of random tokens, where there is no language at all.

**Decision.** If mechanics neurons exist and are over-represented among the poles the audit could not explain, the audit's "not understood" share is partly a limit of asking a language question of a mechanical neuron, and the next explainer gets a mechanical vocabulary (repeat, position, token piece) beside the linguistic one. If they are not over-represented, "not understood" stays on the explainer and the test. Either way the screen leaves a map of mechanics neurons in OLMo-3-7B for the discovery stage.

## 1. Hypotheses and refuting observations

| hypothesis | says | refuting observation |
|---|---|---|
| H_induction | some MLP neurons fire on the second pass of a repeated random-token sequence and not on the first, beyond what position alone gives | fewer than 5 neurons clear the induction line (§4 R1) |
| H_reads-heads | those neurons read the induction heads: zeroing the top induction heads removes most of their second-pass excess | the median excess after ablation is at least 0.75 of the unablated (R2) |
| H_mixed-text | the induction neurons' strongest corpus passages are repeated-sequence continuations, which a role-reading reader calls mixed more often than for matched neurons | the repeated-continuation rate is under 1.2 times matched neurons' (R3); the reader's coherent share is not lower (R5) |
| H_audit | neurons with a mechanics signature are over-represented among the audit's not-understood poles | the share difference's interval contains or lies below 0 (R4) |
| H_boring | activity on random tokens is noise: no neuron's random-token response clears a null built from independent random sets | R1's count is 0 and the position and token rules (§4) flag nothing beyond their nulls |

Open-ended by design, decides nothing: the discovery stage (§6).

## 2. The measurement

**Model.** `allenai/Olmo-3-1025-7B` at T_15 (branch `stage1-step1413814`, revision `373bad25002f1624757a73235c5ca844c6375c25`, the harvest's), bf16, loaded as `infra/aws_pg/jobs/instruments_e1.py` loads it (REUSED `download`). Every MLP neuron of every layer: 32 × 11,008.

**Inputs, generated in the job from seeds, no corpus needed.**
- *Repeated*: 512 sequences, seed 0. Each is 128 token ids drawn uniformly from the non-special vocabulary, followed by the same 128 again (length 256). Pass 1 is positions 0 to 127, pass 2 positions 128 to 255. A BOS is prepended as the harvest did (`<|endoftext|>`, id 100257) and is not a position.
- *Non-repeated A and B*: 2 × 512 sequences, seeds 1 and 2, 256 independent uniform ids each.
- *Narrow-vocabulary*: 512 sequences, seed 3, 256 ids drawn uniformly from a fixed random subset of 2,048 non-special ids (so each id recurs about 64 times): the token-identity and previous-token probes.
- *Natural*: 256 windows of 256 tokens from the W1 corpus the harvest scored (`fetch_corpus`, seed 4; the corpus sha asserted as `reuse_lowlayer.py` does), used only for the known-number gate and the samples.

**Per neuron k, with s_k the neuron's scale** (the bank's T_15 `stats` 99.9th percentile of |a|, read from `../interp_research-neurons-harvest/bank/neurons/w3/grid/1/out/t15_step1413814/stats/layer_<L>.npz`; the builder states the field name):
- induction excess E_k = [mean a_k on pass 2 − mean a_k on pass 1] / s_k on the repeated set, minus the same difference of position halves on non-repeated A (removes position). Null E′_k: the same construction with non-repeated B in the place of the repeated set (two independent random sets, so E′ is noise plus nothing).
- position range P_k = (max − min over 8 position bins of 32 of mean a_k) / s_k on non-repeated A; null from non-repeated B with bins permuted.
- token identity T_k = between-token-id variance / total variance of a_k on the narrow set (ids with ≥ 20 occurrences); previous-token identity U_k the same with the previous id; null: ids permuted across positions.
- random-text activity R_k = mean |a_k| over non-repeated A / s_k.
- weight side, no forward: the column norm ‖w_k‖ of `down_proj`, and the logit vector W_U w_k (unembedding times column): its standard deviation over the vocabulary divided by ‖w_k‖ (low means the column writes mostly outside the unembedding's range) and its mean.
All sums accumulated online in fp32; nothing per position is stored except for the samples.

**Induction heads.** On the repeated set with eager attention, per (layer, head): the mean attention weight from pass-2 position 128 + i to position i + 1 (i from 1 to 126), minus the same on non-repeated A. The top 8 heads by this score are the induction heads. **Ablation:** a second forward over the repeated set with those 8 heads' outputs set to zero (the per-head slice of the attention output before `o_proj`); E_k recomputed as E_k^abl. Failing input for the ablation: 8 random heads with scores in the bottom half, E_k^rand.

**Banked passages for flagged neurons.** For up to 300 neurons in each of: top induction (by E_k above the line), top position (P_k), top token-identity, top previous-token, "unexpected" (R_k ≥ 0.3 and none of E, P, T, U above its line), and a layer-matched random set of 300 (same layer distribution as the induction set, seed 5): read the bank's T_15 `topk` for both poles, fetch the 64-before/16-after windows from the corpus (REUSED `reuse_lowlayer.py`'s readers), and write `contexts/<pole>.jsonl` with the text, the token ids of the 256-token window, the marked token and the rank. For each context, the **repeat flag**: the marked token's preceding 2-gram occurs earlier in the window followed by the same token. The neuron's repeat rate is the share of its 50 contexts with the flag.

**The audit join (offline).** The 300 audited OLMo neurons (600 poles) with their class labels and pass/fail from the already-clean verdict bank (`../interp_research-neurons-explain/bank/w5/`; the analyst names the file and field) joined to the signatures by (layer, index).

**The reader (key 2, today).** SPEC3's Stage 1 question verbatim, 64/16 window, Sonnet 5.5 through the Message Batches API (REUSED `studies/reuse/scripts/judge_items.py --mode coherence`, `judge_verdict.py`): 12-context sets (ranks 1 to 12) for 60 induction neurons, 60 position neurons, 60 unexpected neurons and 60 matched random neurons, plus the adopted controls (30 same-token-same-document, 30 mixed, as `studies/instruments` E0b and E3r constructed them), blind, seed 6, about 300 requests, about $1. Gate coh at 0.85 on both controls; failing input: labels permuted.

## 3. Gates (value, failing input, identity)

| gate | passes when | failing input |
|---|---|---|
| known activation | at 16 contexts of 3 banked poles the job's a_P reproduces the bank's topk.a (REUSED from E1b/E4: ratio of the median absolute difference to the median |a| under 0.05) | the next pole's bank |
| identity | a forward with the hooks installed and no write equals the unhooked forward to 1e-6 relative | one neuron written |
| detector | on one constructed perfect repeat, the top head's induction score is at least 0.3 and E of the top neuron is positive | the same sequence with pass 2 shuffled |
| ablation identity | ablating zero heads reproduces E_k exactly | ablating all heads of one layer changes E_k |
| scale | s_k read for every neuron; no zero or non-finite scale enters a ratio (such neurons counted and excluded) | none |
| samples | `samples/mechanics.jsonl`: 10 random sequences with the activations of 5 named neurons at 8 positions; 5 flagged poles with 3 contexts each and their flags | missing → every rule cancelled |

## 4. Frozen rules (three-way)

- **R1 (H_induction).** Line = the 99.9th percentile of E′ over all neurons, or 0.2, whichever is larger. N_ind = the number of neurons with E_k above the line. N_ind ≥ 50 → holds; < 5 → refuted; otherwise not separated. Reported: the layer histogram of the flagged neurons against the layers of the top induction heads.
- **R2 (H_reads-heads).** Over the top 100 neurons by E_k: the median of E_k^abl / E_k. ≤ 0.5 → holds; ≥ 0.75 → refuted; otherwise not separated. Reported beside it: the same under the random-head ablation (expected near 1).
- **R3 (H_mixed-text, repeat flag).** Median repeat rate of the top 100 induction neurons over the median of the matched random set, bootstrap over neurons (2,000 draws, seed 0). Ratio's interval above 2 → holds; below 1.2 → refuted; otherwise not separated.
- **R4 (H_audit).** Among the 600 audited poles: share with any mechanics flag (E, P, T or U above its line, or unexpected) in the not-understood poles minus the share in the poles whose explanation passed; bootstrap over neurons. Interval above 0 → holds; below 0 → refuted; otherwise not separated.
- **R5 (H_mixed-text, reader).** Coherent share of induction sets minus matched random sets, bootstrap over neurons. Interval below −0.15 → holds; above 0 → refuted; otherwise not separated. Both readings are interesting: a reader who calls induction sets one role has named the mechanical rule, and that is reported as such.

## 5. Predictions, written before any forward

| quantity | prediction |
|---|---|
| N_ind | 200 [50, 1,000], concentrated after the first induction head's layer |
| top induction heads' layers | 2 to 8 of 32 |
| R2 median ratio | 0.4 [0.2, 0.7] |
| R3 ratio | 4 [2, 10] |
| share of all neurons with R_k ≥ 0.3 (active on gibberish) | 0.15 [0.05, 0.40] |
| unexpected neurons (active, no known signature) | 2,000 [200, 20,000] |
| R4 difference | +0.10 [0.00, 0.25] |
| R5 difference | −0.15 [−0.30, 0.00] |

## 6. The discovery stage (exploratory by design)

After the rules are read: an Opus analyst opens, for each family (induction, position, token, previous-token, unexpected), the banked contexts of 20 neurons and writes what the passages have in common that is not their topic, with three quoted contexts per neuron. For the unexpected family it also plots the activation against position, against the current id and against the previous id, and names what it sees. Every named pattern becomes a `NEXT.md` entry with the observation that would refute it. Nothing here changes a rule's reading.

## 7. Compute, lane and money

One job, one T_15 load: 2,048 random sequences and 256 natural windows at 256 tokens (about 600k tokens) with hooks on every layer's `down_proj` input; the repeated set twice more (eager attention for the head scores; the ablation); the context fetch for up to 1,800 poles. Under 30 minutes of wall on an L40S: **0.6 GPU-h**, budget 120 minutes, on a `g6e.2xlarge` (fallback `g6e.4xlarge`) through `./infra/aws_pg/pg run` from this worktree, fresh prefix `results/mechanics/screen/<n>`, `--detach --json`, watched with `pg watch`, `metrics.json` polled, never `job.log`, the reaper deleted after a confirmed termination, the run recorded under `infra/aws_pg/operations/2026-11-04_mechanics_screen_run.md`. If AWS has no capacity on either type within two attempts, the vast lane (an H100, the user's authorization of 2026-11-04 12:54 CST) carries the same job. Cap: **1.5 GPU-h and $5 of API on key 2**, the key's credit lapsing today; the reader batch is submitted as soon as the flagged poles exist, before anything else is written up.

## 8. Code: NEW and REUSED

REUSED: `infra/aws_pg/jobs/instruments_e1.py` (`download`, the T_15 load, the `down_proj` input hooks and the identity assertion pattern), `infra/aws_pg/jobs/reuse_lowlayer.py` (the grid bank's `topk` readers and the corpus windows), `infra/aws_pg/jobs/neurons_harvest.py` (`fetch_corpus`), `infra/pg/neurons_corpus.py`, `infra/pg/alwayson_edit.py` (the hook-and-restore pattern), `studies/reuse/scripts/judge_items.py` and `judge_verdict.py` (coherence mode), `infra/pg/neurons_llm.py` (`run-batch`, `collect-batch`).

NEW, each with a `selfcheck()` on tiny tensors and a weight-free dry run that writes samples: `infra/pg/mechanics.py` (sequence generation from seeds; online accumulators for E, P, T, U, R; the head induction score; the per-head ablation hook; the repeat flag), `infra/aws_pg/jobs/mechanics_screen.py` (the job), `infra/aws_pg/jobs/mechanics_dryrun.py`, `studies/mechanics/scripts/build_items.py` (the reader sets), `verdict_mechanics.py` (R1 to R5, every gate with `--failing-input`), `figures_mechanics.py` (one figure: E_k against layer with the line and the heads' layers; the repeat-rate contrast; the audit shares; the reader shares).

## 9. Runbook

1. Builder (Opus, this worktree): the NEW modules, selfchecks, dry run; `BUILD_NOTES_mechanics.md` (at most 60 lines: what was built, the dry run's printed lines verbatim, deviations, open questions). The coordinator reads the notes and freezes `mechanics-freeze-1`.
2. The same agent as runner: launch, watch, fetch `metrics.json` and `samples/`, record the run; never score. The coordinator opens the samples and answers the three questions (is the input what the spec says; is the output in the expected format; is the scored quantity what the model produced) before any number is written down.
3. Analyst (Opus): `verdict_mechanics.py` once, every failing input, the figure; the reader request file; the coordinator's sanity check on three requests; submit on key 2; collect; R5.
4. Reader (Opus, fresh): recounts R1 to R5 with its own code from the bank; `READ_mechanics.md`.
5. Discovery (Opus): §6, on the banked contexts only; `DISCOVERY_mechanics.md`.
6. Closeout: `results/RESULTS.md` with numbered Results, the grid of §5 filled one to one, `NEXT.md`, the journal.

In parallel with 1: a searcher (Opus, its own worktree) runs the literature search of §10 and prepares the audit join of §2 (the labels file and field, the 600 poles' (layer, index, sign, class, passed)).

## 10. Literature search before the freeze (terms recorded in `QUERIES.md`)

Under the field's names, full text read for each claim cited: induction heads (Olsson et al. 2022) and MLP neurons in induction circuits; "universal neurons" and neuron families (previous-token, position, attention-deactivation, entropy, prediction and suppression neurons; Gurnee et al. 2024, Stolfo et al. 2024); positional and n-gram neurons (Voita et al. 2023); "finding neurons in a haystack" (Gurnee et al. 2023); repetition neurons (Hiraoka and Inui 2025); copy suppression; neurons that respond to random or shuffled input; "polysemantic neurons explained by non-semantic features"; whether any work ties such neuron families to explanation failure in automated interpretability. A hole in three papers is not a hole in the literature; each search gets at least three reformulations.

---

## Amendments before freeze 1 (2026-11-04 13:30 CST, 19:30Z; from the literature search and the audit join, `studies/mechanics/LIT.md`, `QUERIES.md`, `inputs/bank_fields.md`, `inputs/audit_poles.json`; the frozen text above is unchanged; no forward exists)

1. **The scale s_k.** The bank stores the 99.9th percentile of |a| per pole, not per neuron (two values per neuron, differing by up to 4.5 times at the 99th percentile of neurons). s_k is the larger of the neuron's two pole values; every ratio divides by it. Neurons with a zero or non-finite s_k are excluded and counted (the bank shows none: all 704,512 values are finite, 0.014 to 199.5).
2. **The induction heads need the copying sign.** Olsson et al. 2022 define an induction head by prefix matching and a positive copying score; models deeper than 16 layers also have prefix-matching heads that suppress copying (McDougall et al. 2023). Per head, beside the prefix score of §2: the copying score on the repeated set is the mean over pass-2 positions of the head's output (its value-weighted sum passed through its slice of `o_proj`) projected through the unembedding onto the logit of the token at the attended position, which is the correct next token, minus the mean of the same projection onto 32 random token ids. The induction heads are the top 8 by prefix score among heads with a positive copying score. The prefix-matching heads with a negative copying score are reported as a separate list and ablated in a third pass, reported, no rule.
3. **The head-layer prediction of §5 is replaced** before any data: the top 8 induction heads are spread over layers 2 to 24, with the strongest below layer 16 (Crosbie 2025 finds prefix heads spread across layers in Llama-3-8B; Feucht 2025 finds token-copying heads late, OLMo-2-7B included).
4. **R4's groups.** "Passed" (365 poles) and "not understood" (249) overlap by 14 poles. R4 compares the not-understood poles (249: UNK-F and UNK-N) against the understood poles (351: ONE, TWO-REL, UNREL), the audit's own split; `inputs/audit_poles.json` carries both flags.
5. **Token sampling.** Ids with zero count in the harvest corpus and the 1,000 most frequent ids are excluded from every random draw (counts from the corpus `tokens.npy` the job loads for the natural windows), so that neither never-seen ids nor punctuation and function words dominate; the excluded count is recorded.
6. **An early pass-2 window.** E_k is also computed over positions 128 to 143 alone, the first 16 of pass 2, and reported beside the full-pass value, for neurons that fire only at the start of a repeat (Stolfo et al. 2024's entropy-neuron pattern).
7. **A first-positions family.** F_k = mean |a_k| at positions 0 to 3 over mean |a_k| at positions 4 to 255 on non-repeated A. Neurons with F_k ≥ 3 are the first-positions family (attention-sink and first-token neurons; Yona et al. 2025), banked like the other families and excluded from the "unexpected" family, whose definition becomes R_k ≥ 0.3 and none of E, P, T, U, F above its line.
8. **Weight side.** The skew and kurtosis of W_U w_k over the vocabulary are added beside its standard deviation and mean (prediction and suppression neurons carry heavy tails; Gurnee et al. 2024).
9. **R2's scope.** R2 measures the induction neurons' dependence on the token route through the top induction heads, not their total dependence on repetition; a neuron can read a repeat through other heads or through the residual stream, and that is stated with the reading.
10. **A pre-freeze observation from the audit's own text**, decides nothing: of the 600 audited OLMo poles, 13 carry an explanation that describes an in-context repeat, and 12 of those 13 are not understood (UNK-F), against a base rate of 235 of 600 (`LIT.md` summary item 9; the searcher's recount). It is consistent with H_audit and was found before any forward.
11. **Prediction added** for the first-positions family: 300 [50, 2,000] neurons, mostly in layers 0 to 3. **Prediction kept** for everything else in §5.
12. **Already done, recorded.** Heads as inputs failed their room gate in the REUSE program (Results 21 to 22); the audit stories' `C_three_models.md` §4 counted 44 copy-type explanations, 36 of them not understood; the bank's `top_same_token_frac` and `pos0_share` exist per pole. None measures a neuron's response to random tokens.

## Freeze decisions (2026-11-04 13:45 CST, 19:45Z; the builder's report `BUILD_NOTES_mechanics.md`, dry run green at `04d13428f`; no forward exists)

13. **Floors for the position and token lines.** Without a floor about 352 neurons clear each 99.9th-percentile null line by chance. The lines are: P_k above max(the null's 99.9th percentile, 0.2); T_k and U_k above max(the null's 99.9th percentile, 0.10); E_k as §4 R1 states (max of the null's 99.9th percentile and 0.2); F_k ≥ 3 as amendment 7. The null's own count above each line is reported beside every family count.
14. **The ablation identity stays exact** (tolerance 0), as E1's identity arm read on the GPU; it runs before the passes so a failure stops the job within seconds.
15. **The detector gate is recorded by the job and read by the verdict**, which cancels R1 and R2 if it fails; the verdict reads every gate.
16. **The five pole samples go round-robin over the families in the job's order**; the coordinator opens the banked contexts of every family directly, so the samples file need not cover the unexpected family. Recorded as a deviation.
17. **Lane.** AWS g6e.2xlarge (fallback g6e.4xlarge, g6e.xlarge) through `pg`; the forwards take 3 to 4 minutes and an H100 on vast would save about 2 minutes against a lane that needs a top-up and an image rental, so the user's authorization of faster GPUs is noted and not used here. Expected 18 minutes end to end, 0.3 GPU-h.
18. **Eager attention throughout**, including the known-activation gate against a bank harvested with sdpa; the gate's line of 0.05 covers the difference the builder measured on the tiny model (1.4e-3).

## After freeze 1: the screen unblinded (2026-11-04 14:20 CST, 20:20Z; post-unblinding record; the frozen text and rules are unchanged; R5 pending the reader)

**Run.** One job on AWS (`i-0314130d9dcf79292`, g6e.4xlarge after g6e.2xlarge had no capacity), launched 19:42:35Z, STATUS exit 0 at 19:55:28Z, 650 s billed (0.18 h, about $0.54); bank `s3://pg-lineage-769063704696/results/mechanics/screen/1/out/` and `studies/mechanics/results/screen/1/`. Every gate passed on the real model with its failing input failing: known activation 0.0034 against the bank (the next pole's bank 0.978); identity 0 (one neuron written 0.013); ablation identity exactly 0 (all heads of layer 8 ablated 0.960); detector top head (15, 5) at 0.963 with the top neuron's E 1.90 (pass 2 shuffled −0.0007); scale: all 352,256 read, none excluded; samples present. The coordinator opened the samples before any number: the sequence rows are random ids repeated token for token, the pole rows carry real passages with the marked token, and the scored quantity is the model's activation.

**Frozen readings** (`verdict_mechanics.json`; the verdict's lines under the freeze decisions).
- **R1 holds.** 1,336 neurons clear the induction line (0.2; the null's 99.9th percentile is 0.004 and its maximum 0.055, so no null neuron clears it); 99.5 percent of them sit at or after layer 7, the first induction head's layer; the layer histogram peaks at layers 10 to 15. The early-window version flags 1,052. Prediction 200 [50, 1,000]: landed above the range.
- **R2 refuted.** Over the top 100 induction neurons, zeroing the top 8 induction heads leaves 0.771 [0.706, 0.839] of the excess (line 0.75); 8 random heads leave 0.980 and the 8 negative-copy heads 0.990. The response is specific to the induction heads and spread over more than 8 of them (575 heads copy positively; the prefix scores of the top heads are 0.96, 0.92, 0.90, 0.86, 0.76, 0.63, 0.63, 0.57, at layers 15, 7, 19, 7, 23, 19, 13, 12). Prediction 0.4 [0.2, 0.7]: missed.
- **R3 holds.** The top 100 induction neurons' strongest corpus passages carry a repeated-sequence continuation at the marked token in 0.16 [0.11, 0.24] of cases against 0.02 [0.02, 0.04] for layer-matched random neurons, a ratio of 8 [4, 12] (line 2). Prediction 4 [2, 10]: landed.
- **R4 not separated, and the rule had no room**: the token-identity line (0.10 beside a null 99.9th percentile of 0.017) is cleared by 352,073 of 352,256 neurons, because on random tokens the current token explains most of almost every neuron's variance (median T 0.63; the null's 0.016). "Any flag" is therefore true for every audited pole in both groups and the difference is 0 by construction. A spec defect: freeze decision 13 set the floor without data. Per flag, with room: E 0 against 0 (induction neurons are 0.38 percent of all neurons, so the 300 audited neurons were expected to hold about one and hold none), P 0 against 0, U 0.016 against 0.006, F 0.056 against 0.034 (not understood against understood). The audit join cannot see rare families at this sample size; the direct test is the reader on the families themselves (R5).
- **R5 pending.** Batch `msgbatch_016QtFBDccM1WxFooAts5bRA` submitted on key 2 at 20:08:35Z: 240 requests (60 induction, 60 position, 60 matched random sets; the frozen unexpected family is empty; 30 same-token-same-document and 30 mixed controls), $0.64 expected.

**Other observations from the bank** (reported, no rule). Only 1,739 neurons (0.5 percent) reach 0.3 of their natural scale on random tokens (prediction 15 percent: missed by far); the median neuron sits at 0.04. The first-positions family holds 12,875 neurons (3.7 percent), 1.3 percent of them in layers 0 to 3 and most in layers 13 to 31 (prediction 300, mostly shallow: missed). Position flags 1,077 neurons under the 0.2 floor. The frozen "unexpected" family is empty by construction (the T line).

**Exploratory families, registered after unblinding** (`exploratory_families.json`, decide nothing): token detectors, T ≥ 0.9 (2,168 neurons; the job's token family of 300 lies inside it and has banked contexts); unexpected_x, R ≥ 0.3 with no E, P, U or F flag and T < 0.9 (923 neurons, 70 percent in layers 0 to 7; no banked contexts yet; a context fetch is one small job on the same bank). The discovery stage (§6) runs on the four families with contexts and on the signatures of the fifth.

**R5 read (2026-11-04 14:25 CST, 20:25Z).** Batch `msgbatch_016QtFBDccM1WxFooAts5bRA` collected at 20:14:34Z: 240 answers, 0 declined, every reply from `claude-sonnet-5-5`, 464,616 prompt and 42,593 completion tokens, $0.68 on key 2 (estimate $0.64). Gate coh passes (same-token-same-document 29 of 30 coherent; mixed 30 of 30 mixed; permuted labels fail it, 7 of 30). **R5 not separated:** coherent shares induction 0.083 [0.017, 0.150], position 0.100 [0.033, 0.183], random 0.033 [0.000, 0.083]; induction minus random +0.05 [−0.033, 0.150] against the lines −0.15 and 0. The prediction (−0.15) missed, and the rule had almost no room: the sets are a pole's 12 strongest passages across all its clusters, and a reader calls such a set mixed for 58 of 60 random neurons, so no family could read 0.15 below the random family. The informative version of this question compares cluster-level sets, or asks whether a mechanical rule (a repeat, a position, a token piece) explains the set; both are successors, not readings. What the reader did say: the induction neurons' sets read mixed in 55 of 60 cases, with the reader naming "different positions (prose, code, HTML, data)" and mid-word fragments, which is the surface a repeat-continuation neuron presents.

**Standing change, 2026-11-04 14:19 CST (the user's order).** From this time, every API call in this research uses Opus 5.5 (`claude-opus-5-5`), never Sonnet; the user's efficiency comparison behind the order is recorded at https://share.gemini.google/3S6S8eHJ2nwF. The default settings file is now `infra/pg/settings/anthropic_opus55_high.json` (effort high, Batch prices $2 in / $10 out per million); `build_items.py` defaults to it and prints the model. The R5 batch of 14:08 CST ran on Sonnet 5.5 before the order and stands as read; a successor reader stage runs on Opus.

## Errata after the independent read (2026-11-04 14:30 CST, 20:30Z; `results/screen/1/read/READ_mechanics.md`; every frozen number reproduced by the reader's own code, the repeat flag rebuilt on all 174,700 contexts with 0 disagreements; the corrections bind the Results)

- M-a. **R4 is retagged cancelled (no room), not "not separated".** Every audited neuron has T above 0.10 (the minimum is 0.24), so the any-flag share is 1 in both groups by construction and H_audit is untested. The exploratory version without the T flag reads +0.032 [−0.007, 0.077] (not understood minus understood), the direction of H_audit, not separated; it is reported with that label.
- M-b. **R2's refutation is on the point value only.** The median 0.771 sits 0.021 above the 0.75 line and the interval [0.706, 0.839] contains it; 31 percent of bootstrap medians fall below the line. The frozen rule reads the point, so "refuted" stands as the frozen reading, with this sentence beside it: most of the excess survives removing these 8 heads, which does not show that the neurons ignore induction heads. Nine heads have a prefix score above 0.5 with positive copying, and one of them, (19, 31), was not ablated; the 45 top neurons at layers 11 and below, which sit above only the two layer-7 heads, still drop to 0.721.
- M-c. **R1's count is set by the floor.** Without the 0.2 floor, 94,655 neurons clear the null's 99.9th percentile (0.0066): the two-set null is very tight and a small repeat response is widespread. The floor was frozen before the data and the 1,336 stand; the wording "1,336 neurons" means neurons whose second-pass excess is at least a fifth of their natural scale.
- M-d. **Uncounted: 1,237 neurons with E below −0.2** (null 0), neurons that fall on the second pass of a repeat. No rule names them; they go to NEXT as a family to open.
- M-e. **R3 does not depend on code or list passages**: without code contexts the ratio is 6.2 [5.2, 9.6]; in plain prose the repeat rates are 0.230 against 0.049.
- M-f. **The first-positions family is not a position-0 spike.** The excess decays smoothly over about 50 positions (8.2 times at position 0, 2.7 at 16, 1.25 at 63) and position 0 carries 26 percent of the excess at positions 0 to 3; the family's count rises with depth and peaks at layer 26 with 1,319 neurons. On natural text these neurons' position-0 share in the harvest is 0. The family is "early in the context", not "the first token", and the §2 name is kept with that correction.
- M-g. **Why so few neurons are active on gibberish:** a neuron's mean activity on natural text is itself about 5 percent of its scale s, so the 0.3 line asks for six times the natural level; only 39 neurons reach 0.3 on natural text. By layer, random ids make layers 0 and 1 about 3 times as active as text and layers 26 to 31 a third to a half as active.
- M-h. **The T line's saturation is a frozen line with no room, not a flaw in the narrow set:** T's null median (0.0156) is chance, T's median is 0.627, and every layer's median lies between 0.48 and 0.80.
- M-i. The §5 scoring of record: landed, the head layers (amendment 3) and R3; missed, N_ind (above the range), R2, the share with R ≥ 0.3, the unexpected count (0 by construction), the first-positions count and its depth; R4 cannot be scored; R5 missed (+0.05 against −0.15 [−0.30, 0.00]).

## The discovery stage (2026-11-04 14:45 CST, 20:45Z; `results/screen/1/discovery/DISCOVERY_mechanics.md`; exploratory, decides nothing)

The induction family is two kinds: 199 of 300 members near silent on random tokens that read repeats in text (repeat rate 0.20; in the top 100, 0.26 against 0.02), and 51 members with R ≥ 0.5 whose excess is the shrinkage, on the repeated pass, of a one-sign offset that random tokens induce (repeat rate 0.04; the coordinator's recount of the difference −0.16 [−0.24, −0.12]). The offset neurons' strongest corpus passages are incoherent text; the same offset accounts for most of the position family and, by its signatures, for the unexpected_x family. Layer-0 token detectors detect token classes. Window-start neurons track distance from the window start. Eleven patterns with their refuting observations are in the discovery file and in `NEXT.md`. R1's count stands as frozen; the sentence of record for it is "1,336 neurons with a second-pass excess of at least a fifth of their scale, of which about two thirds read repeats and about a sixth are offset neurons, by the opened sample".
