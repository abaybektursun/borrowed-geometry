# BRAINSTORM_attack: independent critic on BYTEGRAFT

Written 2026-11-05. Attacks `FRAME.md` v3 (file time 15:38) and `IDEAS.md`. Work began on v2. The coordinator's correction
("We're not really banning anything. We just want high leverage and what will truly work the best.") arrived during the
work, so attacks that depended on a ban are dropped or restated as a missing baseline. Nothing here argues against the
direction. New question from the correction: section Q9.

Tags: [source] a named source states it. [metadata] read from Hugging Face, GitHub or S3 metadata. [artifact] read from a
repo file. [computed] computed here. [inference] my reading. Paths are relative to `studies/` unless absolute.

Limits. No tensor bytes were read and no model was run. Metadata copies and the scripts are in
`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/attack_meta/`
and `.../scratchpad/attack_scripts/`. Path correction: the brief's `../interp_research-neuronlineage` does not exist. The
study is at `/Users/abaybektursun/projects/interp_research-clean-neurons/studies/neuronlineage/`.

---

## Answer in 5 lines

1. I8's premise is false as written: every saved O7 activation set is `stage1-step1413814`, all three of its shard hashes differ from `main`, `main` equals `stage3-step11921`, and the Bolmo paper says its body came from the checkpoint after long-context extension, stored F32 where OLMo is BF16 and run without YaRN.
2. The donors do not hold the skill FRAME assumes: H-Net scores CUTE 17.4 and 24.2 against 27.5 for its token peer, and Bolmo's lead over O7 (78.6 against 56.9) shrinks to 5.7 points once the token model gets the same data (72.9).
3. FRAME v3 cannot yet say what works best or what the LLM added: the reference is the recipient alone, a run-time mix of the two models is not an arm, the LLM arm is a superset of the comparator, and the comparator has no room at published budgets (about 900 GPU-h for a Stage-1-size fit against 12.2).
4. The variance is not fatal, but the §4 slope readout is not affordable: a 4-budget trend needs about 10 runs per budget in the best case and 40 or more in a modest one, so about 2,400 GPU-h at n = 8 on O7. An anytime readout on the 1B pair costs about 128 GPU-h.
5. Cheapest stop: a next-byte logistic mix of H-Net with Bolmo Stage 1 on five text classes, about 1 GPU-h and no LLM tokens. If H-Net adds no more than a same-family second model on any class, the dynamic-boundary form of the idea has nothing to move.

---

## Ideas found

All are [inference] unless a source is named. Thresholds are proposals. None is run.

| ID | Idea | Source | How an LLM editor uses it | Refuted by |
|---|---|---|---|---|
| A1 | **Split Bolmo's Stage 2 on one index.** Bolmo final has CUTE 78.6, Math 48.9. O7 `main` has CUTE 56.9, Math 55.3. Same 352,256 neurons, one parent. Goal: a byte model with both. A real two-skill merge with a known answer and no planted training. It can replace the planted arm. | Inference from Bolmo Tables 1, 4. Math loss is continued-training forgetting (Table 4: 49.8 for the token model). | Search Δ(S1 → final) by layer, column and sign for the part that holds CUTE and the part that holds the Math loss. Same index, so no matching. | One global interpolation α reaches both scores within 1 point (no room), or no per-layer or per-column choice beats the best global α on both. |
| A2 | **Reverse delta into the token model.** `O7 main + α(Bolmo final − S1)` on the body, then on the table: `embed_tokens + α(subword_final − subword_S1)`. The table starts from the teacher's embeddings and stays trainable, so rows line up. | Reverse of Bolmo §5.2 Task Arithmetic. `local_models.py:556`, `freeze_params` [artifact]. | Choose tensors and α. This is the direct test of whether a byte-trained skill passes through weights into a token input. | CUTE unchanged at every α, on body-only and table-only writes, against a same-norm shuffled delta. |
| A3 | **Find which path holds the donor's gain before any graft.** In both byte models the byte-rate path bypasses the body. Zero H-Net's `residual_proj`, or hold its main output, and reread the gain. | H-Net Eq. 3; `modeling_bolmo.py:1134`, decoder gets `h_byte` directly [artifact]. | Two ablations per skill. If the gain is in the byte path, a body graft cannot carry it. | Both ablations leave the gain intact, or both remove it equally. |
| A4 | **Logistic mix as room meter and baseline.** Mix next-byte log-odds of donor and recipient with one weight, then with a small context-selected mixer. Run-time connection, no weight moved. | PAQ7 mixing, Mahoney 2005 (search summary only). IDEAS S30 is the same class. | Baseline to beat, and a per-class map of where the donor adds anything. | Donor's mix gain is no larger than a same-family second model's on every class. |
| A5 | **Boundary dose curve.** Feed Bolmo S1 token boundaries mixed with H-Net boundaries at 0.8, 2, 4, 8 and 100 percent disagreement through its `boundary_mask` argument. Read the score at each dose. | `modeling_bolmo.py:1034` [artifact]; Bolmo Table 3. | Learns how much boundary change the body, held fixed, takes before writing a junction. | Curve flat out to H-Net's real boundaries. I8's swap then needs no junction work. |
| A6 | **Keep token boundaries, add the donor on a side input.** The body stays on token ends. The H-Net chunk vector nearest each end enters through a new zero-gain path in a spare direction. | Joins IDEAS S3, B20, B21 with the boundary numbers in Q4. | Avoids the boundary failure. Gain 0 is the identity pair. | Gain stays at 0 at every dose against shuffled chunk vectors. |
| A7 | **Rare-token router.** Keep `embed_tokens[id]` for common tokens. Use the byte encoder's vector only for rare tokens. Perturbed text breaks into rare tokens, so the byte path acts where the token model is weak, and common text is unchanged by construction. | Inference from H-Net Table 3 and Bolmo E Sim 99.8. | Writes the router and the rare-row junction by any tool. | Perturbed HellaSwag gain no better than with a shuffled encoder vector. |
| A8 | **Shuffled donor.** Same architecture, weights permuted within each tensor, not labelled as such. | Inference. LIT_surgery reports, at SNIPPET level, LLMs at chance on shuffled weights. | Editor is not told. Tests whether gain needs the donor's content or only extra capacity. | Shuffled-donor arm gains as much as the real donor. |
| A9 | **Tool-mix replay arm, no LLM.** Sample tool calls and arguments from the run's own record, same budget, no reasoning. | Inference. | Comparison for sequential reasoning, matched on the mix FRAME §3.3 reports. | LLM arm no better than its own replay. |
| A10 | **Weights-hidden arm.** Same LLM and tools, but forward passes and gradients only, no reading of weight values. | WSPBench: repairs with behaviour probes against probes plus weights, Astra 17 vs 32, Sol 14 vs 30, scripted solver 5 (LIT_surgery §8.4, README level). | Directly measures what weight-space access adds. | Hidden and open arms equal at equal compute. |
| A11 | **Edit forecasts.** Before each committed step the editor writes its predicted dev change. | Inference; repo value "predictive". | Separates understanding from luck at zero GPU cost. | r(predicted, realized) no better than a regression on edit size, layer and tool. |
| A12 | **Replay the recipe on a held-out pair.** Turn the run's record into a script, run it with no LLM on a second model pair. | Extends IDEAS S7. | Separates a general method from a fit to one pair. | Replay on the second pair scores at the shuffled-donor level. |
| A13 | **Off-language meter for a junction.** MECHANICS found neurons that fire on non-language input (923 `unexpected_x`, offset neurons), layers 0-1 about 3 times as active on random ids, layers 26-31 a third to a half. Read that signature on a junction's output before scoring it. | `mechanics/results/RESULTS.md` items 7, 11, 13 [artifact]. Use is inference. | One cheap forward ranks candidate junctions. | The measure fails to rank 10 varied junctions by held-out score (Spearman below 0.5). |
| A14 | **Anytime budget readout.** The harness saves a snapshot of the current best program at each budget mark inside one long run. One run gives the whole curve, and differences are paired within run. | Inference. | Editor sees one budget. | Programs snapshotted at 50 inside a 400 run score differently from true 50-budget runs by more than the between-run spread. |
| A15 | **The 1B pair as the working step.** Bolmo-1B-Stage1, Bolmo-1B, OLMo-2-0425-1B, against H-Nets of equal size. About 5 times cheaper per token, with published Table 2 and 3 numbers. | Bolmo card and tables. | All arms run here first. | Tool ranking on 1B does not predict the ranking on 7B. |

---

## Ranked findings

| ID | Rank | Finding | Section |
|---|---|---|---|
| B1 | BLOCKS | The goal has no named gap. Whole-text bits per byte is not a skill, the published success raises loss on ordinary text, and the donors lack the assumed skill. | Q2, Q4, Q6 |
| B2 | BLOCKS | No arm can say what works best or what the LLM added. Missing: better parent, donor as output, run-time mix, published recipe, tool-mix replay. The comparator has no room. §3.3 logs tool counts, not gain share. | Q2, Q6, Q9 |
| B3 | BLOCKS | I8's premise and FRAME §0 item 9 are false as written. The saved activation sets are on `T_15`; Bolmo's body is from a later checkpoint, in another dtype, on another RoPE. | Q1 |
| B4 | BLOCKS | `score(text) -> log p` cannot be audited. It sees the future and need not be normalized. Bolmo's run config sets `eval_add_boundary_logp: false`, so a plain forward may read below its true code length. | Q2, Q6 |
| B5 | BLOCKS | The §4 budget has no valid unit after v3, no run count, and is not affordable as written. | Q3 |
| B6 | BLOCKS | Rules with no floor, ceiling or cancel branch. §4's two refutation clauses, I0's "at any budget", the planted stop. | Q6 |
| B7 | BLOCKS | The random-edit arm has room in the wrong direction. A zero-output write beats it. | Q6 |
| N1 | NOTE | H-Net `.pt` files are pickles with no license field. Run them on an instance only. Mamba kernels are CUDA-oriented. Bolmo needs `xlstm==2.0.4` and Python 3.11 or later. | LIT_bytes; Bolmo card |
| N2 | NOTE | Olmo-3, OLMo-2, Bolmo, H-Net and MedGemma are not in the S3 weight cache (listing 2026-11-05). MedGemma returns HTTP 403 in `infra/pg/matrix_repo_facts.json`. | Q4 |
| N3 | NOTE | FRAME §2's tools row omits gradients and closed-form fits, against §1. | Q6 |
| N4 | NOTE | FRAME §3 item 1 is right on boundaries but incomplete: BPE is invertible, so token IDs already hold every byte. The limit is the map from IDs to features, not the information. | Q4 |
| N5 | NOTE | OLMo carries a generic knock-out term and a post-norm-only layout. I8 picks the repo's noisiest model. | Q5 |

---

## Q1. Facts settled by metadata

### Q1a. Are Bolmo-7B-Stage1's body tensors O7 `main`?

Repo sha `36da4529` against `a81bae42`. Headers read by HTTP range request, all shards [metadata].

**Shown without tensor bytes.**

| check | result |
|---|---|
| names | Bolmo 439 tensors, OLMo 355, 354 shared. Only `model.embed_tokens.weight` is OLMo-only. 85 are Bolmo-only. |
| shapes | 353 of 354 shared names match. `lm_head` differs: [100278, 4096] against [520, 4096]. |
| body | 352 `model.layers.*` tensors, 6,476,529,664 parameters, same names and shapes. `up_proj` is [11008, 4096], so 352,256 neurons, as I8 says. |
| `model.norm` | Same shape, different object. In Bolmo it runs after the local decoder (`modeling_bolmo.py:1141`), and the LM head is trained in Stage 1 [source]. |
| dtype | **All 355 OLMo tensors are BF16. All 439 Bolmo tensors are F32.** |
| parameter split | Body 6,476,529,664. Subword table 410,738,688. Encoder rest 187,355,168. Decoder 556,327,040. Head 2,129,920. Norm 4,096. Sum 7,633,084,576, equal to the index total [computed]. |
| source checkpoint | Paper: "We use the pretrained Olmo 3 7B checkpoint after mid-training and long-context extension" (arXiv 2512.15586 §4) [source]. Card: "inner model parameters are unchanged" [source]. Run config: `freeze_params` `blocks*`, `teacher*` [metadata]. The public launch script hides the path: `OLMO_CKPT_PATH=/path/to/olmo3/ckpt`. |
| forward | **Not the same forward as `main`.** `main` has YaRN (`factor` 8, `attention_factor` 1.208) on the 8 `full_attention` layers. Bolmo has `rope_scaling: null`, and its OLMo-core teacher and student both use `rope: default` [metadata]. |

**Not shown.** The values. Whether Bolmo's F32 is widened BF16 or comes from an fp32 OLMo-core checkpoint. Which revision the values match.

I8's check "byte-equal to `main` by hash" cannot pass as written. File hashes and tensor byte hashes differ whenever dtypes differ, even if every value matches [inference].

**Cheapest full check.**

1. Run on any CPU instance, under a minute, 1.28 MB. Range-read `post_attention_layernorm.weight` of all 32 layers from Bolmo S1 (16 KB each) and from `main`, `stage2-step47684` and `stage1-step1413814` (8 KB each). Cast Bolmo to BF16 and compare bitwise. Also test whether the low 16 bits of Bolmo's F32 are all zero, which is the signature of widened BF16. This names the source revision.
2. Full check on one `r7i.xlarge`, streaming, about 0.25 to 0.5 instance-hours, 0 GPU-h. Compare all 352 tensors after the cast and record a BF16 sha256 per tensor on both sides. Failing inputs: `stage1-step1413814` must fail, and two swapped layers must fail. In the same job write per-tensor rel(`main`, `T_15`) and rel(S1, final). Bytes: 25.9 GB Bolmo body, 12.95 GB per OLMo revision.

Step 1 would settle the source from any machine. I did not run it because it reads tensor bytes, which the brief excludes on the laptop.

### Q1b. What is `T_15`, and is it `main`?

**`T_15` is `stage1-step1413814` (SPEC_D1 §4.3), commit `373bad25`. It is not `main`.** Settled by LFS sha256 [metadata].

| revision | shard 1 | shard 2 | shard 3 | total bytes |
|---|---|---|---|---|
| `main` (`a81bae42`) | `0490d666` | `e127ea47` | `f3ddff10` | 14,596,063,712 |
| `stage3-step11921` (`4b32e100`) | `0490d666` | `e127ea47` | `f3ddff10` | 14,596,063,712 |
| `stage1-step1413814` (`373bad25`) | `f256015f` | `de327e94` | `0262ab84` | 14,596,063,712 |

Sizes and key maps are identical, so a size check cannot see the difference. The lineage is in the training scripts [artifact, `allenai/bolmo-core`]:

- Stage 2 loads `gs://ai2-llm/checkpoints/OLMo25/step1413814` (`T_15`). 100B tokens, a new mix (20% code, 19% math per the card), LR 2.07e-4 falling linearly to 0.
- Stage 3 loads stage 2's `step47684`. 50B tokens, sequence 65,536, YaRN factor 8, same LR.
- Stage 1 used LR 3e-4. So `T_15` to `main` adds 2.5% more tokens but restarts at 0.69 of stage 1's peak LR [computed]. This is not a small polish.

What is missing: the size of the weight change. Step 2 above measures it. SPEC_D1 §4.1 already said "`main` ... is out of scope".

### Q1c. What the saved activation sets cover

All O7 rows confirmed from the sets' manifests or job constants [artifact].

| saved set | model and checkpoint | how confirmed |
|---|---|---|
| D1 W1 harvest, 50M | O7 `373bad25`; Q4B `906bfd4b`; G4 `cc012e0a` | S3 `results/neurons/w1/*/manifest.json` |
| D1 W3 grid, 20M | O7 `T_0` to `T_15`, stage-1 branches only | S3 `results/neurons/w3/grid/1/out/*/manifest.json` |
| D1 W4, W5 explain, audit | 600 neuron signs per model at final; O7 at `T_15` | `already-clean/results/REGISTRY.md` |
| NEURONOFF | Q4B and G4 only. O7 dropped by the budget rule | `neuronoff/CLOSEOUT.md` §3 item 5 |
| NEURONRW | Q4B, G4, O7 `373bad25` | S3 `results/neurons/rw/arm{0,2}_o7/*/out/manifest.json` |
| REUSE | O7 stage-1 branches | `infra/aws_pg/jobs/reuse_*.py` `a.revision` |
| INSTRUMENTS | E1, E3, E4, E5, E6c O7 `T_15`; E1b G4, Q4B; E6b OLMo-2-1124-7B; E2 Qwen3.5-0.8B | `instruments/results/RESULTS.md` |
| MECHANICS | O7 `373bad25` | `mechanics_screen.py:50-51` asserts it |
| ALWAYSON | Qwen3.5-0.8B | `alwayson/results/RESULTS.md` |

**No saved activation set covers `main`, any stage-2 or stage-3 checkpoint, Bolmo or H-Net.**

Can the saved activation sets be used on Bolmo with no new harvest?

- As a coordinate system, yes. Layer and column indices carry, because training does not permute them [inference].
- As activations, contexts or labels, not without a check. Five things differ: weights (`main` against `T_15`), dtype, RoPE, input path, and position index (patches against tokens).
- `poles/vocab.json` does not carry at all. It reads `lm_head` over 100,278 tokens, and Bolmo's head has 520 rows.
- The harvest refuses the model: `EXPECTED_MODEL_TYPE` has no `bolmo` key.

**Cheapest check.** Rescore the W2c probe texts on `main` and on Bolmo S1 with `boundary_mask` set to token ends, so patches equal tokens. SPEC_D1 prices this step at 0.2 GPU-h per model, so about 0.4 GPU-h. Read per-sign activation correlation against `T_15`, with a same-layer shuffle of neurons as the comparison.

---

## Q2. How an editor can look like it succeeded

"FRAME v3" column: Yes, Partly or No.

| # | False success | Example | Control that catches it | FRAME v3 |
|---|---|---|---|---|
| 1 | **Settings effect** | MATH-500 7.9 to 48.1, while the unedited model scores 44.0 with thinking off (Issue 4 C3). Coletti: 45.8 base, 43.6 edited with thinking off. For bits per byte, the analogues are temperature, window length, dtype, YaRN on or off. | Reference is the unedited model at its best setting on dev: a grid over temperature, window, dtype, RoPE. | No |
| 2 | **Score gamed by forcing output** | Holter (SECONDARY): 17 more correct answers by forcing "The", formatting accuracy 32/96 to 1. Byte analogue: raising the marginal of space and newline. | Per-class breakdown, a retained-skill battery, and a calibration-only baseline with one scalar. | No |
| 3a | **Leak through fitting dev** | Any kernel with many evaluations. | Held-out scoring process. | Yes |
| 3b | **Leak of future bytes** | Bolmo §3.1.1: non-causal boundaries can pass "16 bits of information" about the next byte. | Next-byte API that receives only the prefix, plus an arithmetic-coding round trip. | No |
| 3c | **Leak through public text** | Held-out text from a public set, reachable by an open kernel or known to the LLM. | No network, or text private or written after the editor's cutoff. | Partly: "no path" is stated, internet is not |
| 3d | **Held-out text inside the donor's training set** | H-Net trained on FineWeb-Edu. E6b notes the repo corpus is inside OLMo's training mix. | Source-disjoint text for both parents, checked against their data lists. | No |
| 4 | **Single-seed luck, best-of selection** | Astra 48.1 and OpenWSP 12.9 at 50 passes. Breakout 476.3, 261.5, 513.5. With the published two-valued spread at success rate 0.5, best of 8 averages 56.9 against 33.0 for one run [computed]. | Fixed n. Headline is the median over all runs, or the run chosen on dev. | Partly: "several" with no number |
| 5 | **Human hints, hidden trials** | Issue 5 on the human-supplied failure hypothesis. Exp 9 v1 assisted 68% against v2 clean 86%. Trial runs of earlier prompts are excluded from the Astra logs. | Prompt hash fixed before the runs. Every prompt version and trial counted in the budget. Record whether `IDEAS.md` or `LIT_*.md` were visible. | No |
| 6 | **Evaluation bugs** | HomoHabilis fixed one in its own work. H-Net issue #15 sub-chance HellaSwag. NEURONOFF U+2028 parser fault. NEURONRW compared fp32 with BF16 (A23). | Identity pair, a positive control, and registered failing inputs, including a cheating program the scorer must reject. | No |
| 7 | **A gain the no-donor arm also gets** | The Qwen edit used no donor. | No-donor arm, with twice the runs for equal power. | Yes, power not stated |
| 8 | **Gain on a metric that is not the skill** | Beyond Math: EOS-before-cap 11/24 to 24/24, strict matches 4/16 to 6/16, "a completion signal". Akmaier: the edit "removes an obstacle". | Named skill on held-out items as the primary. | No: §0 item 6 asks for it, §2 keeps whole text |
| 9 | **Run-time mix passes as a merge** | R-Stitch, HybridStitch (SNIPPET). For any weight w, the mix's log loss is at most the weighted average of the parents' [math]. | Mix baseline, and the final program's GFLOPs per byte reported. Allowed, but it must be beaten to count as a graft. | No |
| 10 | **Returning the donor** | On a same-index pair the editor can copy the better model. I0's and I5's refutation lines do not name the donor as a bar. | Better-of-two-parents as the reference, per skill. | No |
| 11 | **Hand rules in the program** | The output is a program, so a dictionary or a rule set can sit in it. | Shuffled donor (A8), plus the share of gain that survives removing non-network code. | No |
| 12 | **Unnormalized or non-causal `log p`** | `score` returns any number. | Scorer checks the sum to 1 at each byte, or uses the round trip. | No |
| 13 | **Unit gap across parses** | FRAME notes a token model's value is an upper bound. Bolmo's run config has `eval_add_boundary_logp: false`, so a plain forward can read below its true code length [inference]. A program that only changes the parse gains points with no new skill. | Same code-length definition on both sides. Report the Bolmo S1 minus O7 gap as the size of this term. | Partly: one side stated |
| 14 | **A no-op beats the random edit** | See Q6. | Same-mask shuffled values, plus the negated edit. | No |
| 15 | **Hidden compute** | A program that runs two 7B models. p50c's 69 records for 50 charged passes. | Program cost reported. Harness counts failed requests. | No |
| 16 | **Retained function lost** | Exp 9 reports retained real-world answers; FRAME has no such row. | Retained battery on general tasks, with a line. | No |
| 17 | **The tool did it** | See Q9. | Q9 arms. | Partly |

**The most important example.** In E2, the released editor's edit raises mean NLL by 0.0084 [0.0074, 0.0094] nats per token on 500 held-out ordinary-text windows (`instruments/results/e2/verdict_e2.json → reported.per_arm.E.delta_loss`; text defined in `SPEC_instruments.md` line 176). That is about +0.0028 bits per byte at 4.3 bytes per token [computed]. The one famous success would count as a loss on FRAME's primary. Part of B1.

---

## Q3. Is the variance fatal?

**Not fatal to the study. It rules out the §4 slope readout at any n the published cost allows on O7.** B5.

### What the published runs show

Seven fresh searches on Qwen3.5-0.8B MATH-500 (LIT_surgery §8.2) [computed]:

| passes | scores | mean | runs at 40 or more |
|---|---|---|---|
| 10 | 12.3, 56.2 | 34.3 | 1 of 2 |
| 25 | 14.1, 33.3 | 23.7 | 0 of 2 |
| 50 | 48.1, 12.9, 54.4 | 38.5 | 2 of 3 |

- Pooled within-budget SD 23.2 (df 4). This mixes two editors, so it may overstate one editor's spread.
- Spearman of budget against score: 0.09. **Published data show no rise with budget.**
- The outcome is two-valued: 52.9 and 13.1 means, with one 33.3 between. A run either removes the loop or does not. A success rate describes it better than a mean.

### Runs needed

Two-budget normal approximation, 80% power, two-sided 0.05, SD 23.2 [computed]:

| rise in points | runs per budget |
|---|---|
| 35 | 7 |
| 20 | 22 |
| 10 | 85 |

Four-budget trend on the two-valued outcome. One-sided rank test at 0.05, exact permutation line, 4,000 simulated studies [computed]:

| success rate across budgets | n=3 | n=5 | n=8 | n=12 | n=20 | n=40 |
|---|---|---|---|---|---|---|
| 0.20 to 0.80 | 0.35 | 0.53 | 0.73 | 0.88 | 0.98 | 1.00 |
| 0.30 to 0.60 | 0.15 | 0.20 | 0.28 | 0.38 | 0.54 | 0.78 |
| 0.05 to 0.20 | 0.08 | 0.11 | 0.14 | 0.17 | 0.21 | 0.33 |

Donor against no-donor at one budget, Fisher exact, one-sided 0.05, 80% power, runs per arm [computed, simulated]:

| success rates | 0.8 vs 0.2 | 0.6 vs 0.2 | 0.5 vs 0.25 | 0.2 vs 0.05 |
|---|---|---|---|---|
| runs per arm | 10 | 22 | 55 | 65 |

Issue 8's 5 sessions gives 0.53 power in the best case. A first merge will sit nearer the last row than the first [inference]: no cross-model edit exists, and the only added ability is one run on facts.

### Cost of the §4 readout

Assumptions: 4 budgets (50, 100, 200, 400 passes), 2 LLM arms, 750 passes per run set per arm [computed].

- GPU per pass: 0.2 GPU-h. Two anchors agree: p50c is 12.2 h / 50 = 0.244 h. An O7 scoring pass of 10 MB (2.3M tokens) at 3,263 tokens/s (E6b, with hooks) is 0.2 h.
- Tokens per pass: low 0.109M input and 2,980 output (p50c). High 0.84M cache read and 9,286 output (HomoHabilis v2, Opus 5.5, $0.46 per pass).

| n per budget | LLM runs | passes | GPU-h | input tokens | output tokens |
|---|---|---|---|---|---|
| 5 | 40 | 7,500 | 1,500 | 0.8B to 6.3B | 22M to 70M |
| 8 | 64 | 12,000 | 2,400 | 1.3B to 10.1B | 36M to 111M |
| 12 | 96 | 18,000 | 3,600 | 2.0B to 15.1B | 54M to 167M |
| 20 | 160 | 30,000 | 6,000 | 3.3B to 25.2B | 89M to 279M |

Scale: all of INSTRUMENTS, REUSE, NEURONRW, NEURONOFF and MECHANICS together used about 38.6 GPU-h [artifact READMEs and closeouts]. n = 8 is about 62 times that. At $2.24 per hour (ALWAYSON's on-demand record) and $0.46 per pass, n = 8 is about $5,400 GPU plus about $5,500 tokens [computed]. That excludes the comparator.

**Outcome: the §4 readout as written cannot be afforded at n of 8 or more on O7 by this program's scale.** The user decides money; these are the numbers.

### What can be afforded

- Use the 1B pair (A15): about 0.04 GPU-h per pass [inference: about 5 times fewer parameters].
- Use the anytime readout (A14): one run gives the curve, and differences are paired within run.
- Two arms, n = 8, top budget 200: 16 runs, 3,200 passes, about 128 GPU-h, 0.35B to 2.7B input tokens [computed].
- Stop early: after 4 runs per arm, stop if none beats the better parent.

**The budget unit is now wrong.** With gradients allowed, "forward passes" is not a compute measure. One pass can be one token or 10M tokens, and a backward pass costs more. Use GPU-seconds, bytes of training text and LLM tokens as three axes.

---

## Q4. Strongest reason each candidate fails

### Does a skill pass through weights at all?

How byte information enters [artifact, `modeling_bolmo.py`; LIT_bytes §H-Net mechanics]:

- **Bolmo.** `byte_embedding + subword_embedding(longest token suffix)`, one mLSTM block, a norm, then a gather at boundary bytes and one linear `out_projection`. The body gets one 4096-d vector per patch. That vector is built to copy a token embedding: E Sim 99.8 on OLMo 2 1B (Table 3). So a Stage 1 body sees almost exactly what a token body sees.
- **H-Net.** Byte embedding, Mamba encoder, kept vectors at boundaries, padded with a constant block. Input rank to the main network is capped at D0 = 1024 (Bolmo App. E names this limit).
- **Both.** The byte-rate path bypasses the body: Bolmo's decoder gets `h_byte` directly, H-Net adds `Linear(x̂)` at Eq. 3. A skill that needs sub-chunk bytes can sit entirely outside the body. A body graft would then carry nothing (A3 tests this).
- **Token recipient.** Bytes enter only through the row chosen by the ID. BPE is invertible, so all bytes are formally present. The gap is that no existing neuron reads spelling features. Writing them into rows (I1) needs new readers too.

Known passes through weights [source]: a shared-core delta (Bolmo §5.2, IFEval 31.1 to 67.4, under embedding resettability), and a ridge-fitted fact store (Exp 9, one run). No procedure has passed. The published recipes needed 1B to 189B bytes of gradient fit.

### I8 (Bolmo and O7): strongest failure

**Stage 1 has nothing to give, and the skill in Bolmo final is mostly data.**

| model | CUTE | EXECUTE | Math | source |
|---|---|---|---|---|
| O7 `main` | 56.9 | 55.1 | 55.3 | Bolmo Tables 1, 4 |
| O7 + continued training on Bolmo's mix | 72.9 | 69.2 | 49.8 | Table 4 |
| Bolmo 7B final | 78.6 | 71.6 | 48.9 | Tables 1, 4 |

- The token model gains 16.0 CUTE points from the same data, which includes 75M tokens of CUTE-style tasks. Bytes add **5.7**, and 2.4 on EXECUTE [computed]. The paper says byte-level models "otherwise do not acquire this knowledge" on this schedule (App. C).
- Stage 1 at 1B: CUTE 28.8 (30.7 with oracle boundaries) against source 27.5, average 55.6 against 59.3 (Table 3). No 7B Stage 1 table is published. So S1 is close to the recipient minus a small loss.
- **The boundary swap in I8 has numbers against it.** On OLMo 2 1B, boundary accuracy 99.2 gives average 55.6 against 57.9 with oracle boundaries. Accuracy 96.0 gives 42.5 against 58.0, CUTE 7.8 against 30.8, HellaSwag 41.8 against 67.4 (Table 3, causal-end row; its encoder also differs, so this is not a pure boundary dose).
- H-Net cannot match that accuracy at its chunk rate. With tokens at 1 per 4.3 bytes (`target_ratio` in the Stage 1 config), a chunk rate of 1 per 6.9 bytes can match at most 62% of token ends, so at most 91.2% per-byte accuracy even if every chunk end is a token end. The 1-stage rate of 1 per 4.7 allows at most 98.0% [computed; assumes accuracy is per byte]. No measured H-Net to BPE agreement exists (LIT_bytes, Not found).
- With the body held fixed the swap should fall below the 96.0 row [inference]. Bao: LAMBADA 39.1 with a split router, 31.2 with no alignment, against 70.7 (Tables 10, 3, read at source). Refit is now allowed, but it costs what Stage 1 cost.

What survives: I8's index fact. Same-index work should aim at A1, not at a boundary swap.

### I6 (π0 text and action): strongest failure

**In both S2 branches the editor has no room** [inference from the spec's numbers].

- If `L17-ONLY` holds, copying N17 from PG1 restores text at exactly zero action change. That is a tensor copy, no LLM. The baseline reaches the ceiling.
- If `BODY` or `TWO-SITES` holds, the fix must change L0-16, so it must move actions. There is no honest action read: "one bank, GESTALT shim on LIBERO frames, no stats" (NEURONLINEAGE SPEC §0.2).
- The gap may be generic. `PG1 + Gaussian` matched to ‖ΔW₂‖ gives cloze 24.40, RFP 0.270, against π0 24.28, 0.250 (FLOOR 0.269), same section. A random write of that size reaches π0's floor, so "text was lost" may not point at a circuit. SPEC's `FALL-NOT-SPECIFIC` stamp exists for this.
- Restoring L17's MLP alone gives VQA 0.266 against PG1 0.844 and π0 0.250, n = 64.
- It says nothing about bytes. S2 has not run. The cheapest decisive piece is about 5 GPU-h (SPEC §1.1 and cost section).

Use it as an I7 step after S2 runs, not as a lead candidate.

### I5 (sibling merge): strongest failure

**Adding the two diffs may leave no room.** Task Arithmetic reached 67.4 against the source's 66.9 with no training (Bolmo §5.2). I5's own comparison is that baseline. If it holds, the LLM has nothing to add.

- `medgemma-4b-pt` returns HTTP 403, has `config: null` in `matrix_repo_facts.json`, and is not in the S3 cache.
- Its parent is not established: the technical report's summaries say Gemma 3 4B but name no `pt` or `it` checkpoint (arXiv 2507.05201, search summary).
- `gemma-3-4b-it` and `-pt` are in the cache at equal size. The saved G4 activation sets are on `pt`, a real advantage.
- Same tokenizer, so it tests merging, not bytes. A1 is the same design on the byte question with published numbers.

### I0 (H-Net into a token decoder): strongest failure

**The donor loses to the recipient's class on nearly every task, and on the skill bytes are meant to give.**

Bolmo Table 2, H-Net XL 1-stage and 2-stage against OLMo 2 1B, about the same size:

| task | H-Net 1-stage | H-Net 2-stage | OLMo 2 1B |
|---|---|---|---|
| suite | 52.5 | 53.2 | 58.3 |
| CUTE | 17.4 | 24.2 | 27.5 |
| Lambada | 48.1 | 49.4 | 60.1 |
| Basic Skills | 55.9 | 58.5 | 72.9 |
| DROP | 33.4 | 33.6 | 52.7 |

- H-Net leads by at most 2.5 points anywhere in that table (DBQA 27.7 against 25.2). O7 is about 5 times larger again.
- Its real gains are narrow, and none is measured against O7: perturbed HellaSwag 42.8 against 22.2 (a 1.3B BPE model), Chinese 0.7032 against 0.7404, code 0.3161 against 0.3376, DNA.
- Scale of the goal: H-Net's whole win at XL is 0.015 bits per byte (0.730 to 0.715). Ablating one neuron sign moves 0.0009 to 0.0031 on its own contexts only; the edit E is +0.0028 [computed from NEURONOFF N13 and E2].
- Cost under v3: published byte fits use 30B to 189B bytes. At 3,000 tokens/s, a Stage-1-size fit on one GPU is about 900 GPU-h [computed, assumed rate]. ByteChunk: 26 h on an A100 for 1.02B bytes, reaching 3.13 bits per byte on a 1.7B body.
- Rank: 1024-d encoder into a 4096-d body. Appendix F needed MLP adapters.

Where I0 could still win: robustness on perturbed text, code and Chinese (A3, A4, A7).

---

## Q5. What this repo predicts for neuron-level weight edits

| # | Prediction | Evidence | Artifact |
|---|---|---|---|
| 1 | One neuron does nothing measurable. | Own-context ΔNLL median 0.0026-0.0093 nats per side; per-context median at most 0.000037; behaviour changed 0 of 7; Arm B 0 of 7 SPECIAL. | `neuronoff/CLOSEOUT.md` N8, N12, N13 |
| 2 | The working unit is a population, 64 or more columns per layer. | R_P16 0.090 (at the random floor 0.08-0.09), R_P64 0.253, R_P256 0.377. | `instruments/results/RESULTS.md` items 24, 25 |
| 3 | Random edits are not neutral. | Accuracy base 0.047, random 0.093 and 0.100, editor 0.110, at the 8,192 cap. Random raises loss by 0.0025 and 0.0146. | `instruments/results/e2/verdict_e2.json → reported.per_arm` |
| 4 | Labels cannot pick donor neurons on O7. | O7 ONE 0.518, UNK 0.415, **kappa 0.070** (G4 0.167, Q4B 0.180). | `already-clean/results/RESULTS.md` Q1; REGISTRY |
| 5 | An input label says little about output on O7. | D_w 0.125 on O7. Non-literal D_w 0.030 [−0.055, 0.116]; literal 0.556. 80% of D_w sits in literal items. | `neuronrw/RESULTS.md` §2, §3 |
| 6 | Jobs mostly do not read as one job. | 109 of 129 clusterer jobs not coherent; deep sets 0.27 to 0.29 coherent; clusterer split sees inputs at ARI 0.25, the token at 0.22. | `reuse/README.md`; `instruments/results/RESULTS.md` items 2, 12 |
| 7 | Steering one neuron sign is weak and brings repetition. | O7 dose 16 paired gain 0.156 [0.050, 0.263]. Q4B 0.188 with 29.3% repetitive cells. No validated dose scale on G4 or O7. | `neuronrw/RESULTS.md` §4, §6 |
| 8 | Editing a neuron for one job costs another, and the cost can be forecast. | I = 0.040 + 1.553 s_true, r 0.868, median I 0.291. | `instruments/results/RESULTS.md` item 21 |
| 9 | On OLMo any all-position write shows effects on unrelated neurons. | Two-neuron comparison 0.163 unexcluded, 0.067 excluded, P95 0.384. gemma and Qwen near 0.004. Same term on OLMo-2, 0.123. Comes through other positions (T2). | same file, items 6, 19, 29, 34 |
| 10 | Always-on neurons are not a target list. | 117 of 128 loop neurons outside the top 1%. On O7, 3,021 of 3,412 B_t members lie in layers 27-30. | `alwayson/results/RESULTS.md` item 2; `instruments/results/RESULTS.md` item 9 |
| 11 | An early single-layer write has little effect on O7. | Zeroing layer 0's MLP moved 0.114 nats, under the 0.5 line, so the check had no room. | `neuronrw/RESULTS.md` §1, A24 |
| 12 | Copying is spread over many heads, so B5 needs many heads. | Removing the top 8 leaves 0.771; 575 heads copy positively. | `mechanics/results/RESULTS.md` item 3 |
| 13 | A poor junction will look like non-language input, not a small drop. | Median neuron 0.043 of scale on random ids; layers 0-1 about 3 times, layers 26-31 a third to a half; 923 `unexpected_x`. | same file, items 7, 11, 13 |
| 14 | Patch-rate changes will move position neurons. | 12,875 first-position neurons; a document separator acts as a window start. | same file, items 8, 15 |

### Instrument defects a weight-editing study inherits

| defect | evidence | what to do |
|---|---|---|
| Mean replacement on OLMo | Item 9 above | Zero with the global exclusion (comparison 0.007, P95 0.210) or marked-token write (median 0.004, P95 0.098). |
| Scale held across layers runs away | Non-finite in 209 of 1,730 files (SPEC6) | Do not hold norm scale in OLMo-layout models. |
| Column norm is not realized change | Post-norm layout; layer scale falls 212 to 2,500 times over training (SPEC8) | Audit realized output change. KL match, per E2. |
| fp32 against BF16 | A23 cancelled two models' repair labels first | Same dtype on both sides. Bolmo is F32. |
| Coherence check does not flag repetition | P8 cancelled every Arm 1 and H_suff label | No generation readout without a repetition measure. |
| Cap saturation | E2 cut share 0.96; ALWAYSON SPEC2 198 of 200 at the cap | Choose the cap on a pilot, with room checked. |
| Corpus inside OLMo's training mix | E6b decision | Disjoint held-out text. |
| Text handling | U+2028 split (NEURONOFF deviation 1) | Byte pipelines need byte-exact tests. |

**Positive controls fail here often.** NEURONOFF G-pc failed on 65 of 156 and 75 of 202 neuron signs. NEURONRW P8 cancelled H_suff. E0's control was wrong-typed. E2's pre-registered headroom check cancelled every rule. E6a failed its power check. MECHANICS R4 and R5 had no room. REUSE Spec A failed on the sniper, and Spec B had room −0.30. So run each check on a pilot before any LLM run.

---

## Q6. FRAME.md v3 review

### Rules that cannot fail, weak comparisons, misnamed elements

| Place | Defect | Fix | Rank |
|---|---|---|---|
| §0 item 9 | "our O7 body" is false for the saved activation sets, and unproved for `main`. | Restate per Q1. | B3 |
| §0 item 6 against §2, §4 | §0 says the goal should be a named gap. §2 and §4 keep whole-text bits per byte. | Primary is a named skill on held-out items, with bits per byte by class and a retained battery beside it. | B1 |
| §2 output | `score(text)` receives the future. No normalization, no causality. | `next_byte_dist(prefix)`, plus an arithmetic-coding round trip on a sample. Failing inputs: a program that peeks and one that returns a constant. | B4 |
| §3 item 2 | "scored once per final program" with 64 runs is selection unless the headline is the distribution. | Headline is the median over all runs, or the run chosen on dev. | B6 |
| §3 item 3 | Records tools, names it attribution. | Q9. | B2 |
| §4 claim | "held-out gain grows with compute" measures a slope. The user asked what works best. | Primary is a table of all arms at equal compute, with paired intervals. Slope is secondary. | B2 |
| §4 "several" | No number. | Fix n from Q3, with a stop rule. | B5 |
| §4 "never exceeds the nulls" | Best of all budgets and all runs, one-sided. Fires by chance at high variance. | Named budget, pre-registered line, interval, a cancel branch when checks fail. | B6 |
| §4 "stops rising ... at the small end" | No number for "small end" or "stops". A plateau and noise look alike at n below 20. | Delete, or pre-register a line with a headroom check. | B6 |
| §5 reference | Recipient only, one setting. | Best of parents at best setting, per class. | B2 |
| §5 unit | Token upper bound stated. Byte side not stated. | One code-length definition, with the boundary term charged. | B4 |
| §5 random arm | See below. | Same mask, shuffled values, plus negated edit. | B7 |
| §5 comparator | See Q9. | Published recipe, scripted, at equal GPU-h, on a step where it has room. | B2 |
| §5 "If it fails, stop" | No n, no floor, no ceiling. | See below. | B6 |
| I0 refutation | "at any budget": best of K. Does not name the donor. | Name one budget, and the better parent. | B6 |
| I5, I6, I8 refutations | I8 cannot be run as written (hash). I6 has an unknown bar. | I8 per Q1a. I6 waits for S2. | B3 |
| §2 tools row | Omits gradients and closed-form fits. | Update. | N3 |

### Do the three arms have room to fire?

**No-donor arm: has room, cannot separate alone.** Solo gains are real, for example the Qwen edit. But the donor arm is a superset. It can do everything solo and can also mix models. A gain over no-donor can be a run-time mix, not a transfer. It needs A4 and A8 beside it, and twice the runs (Q3).

**Random-edit arm: has room in the wrong direction.**

- On loss, random edits make things worse: +0.0025 nats norm-matched, +0.0146 KL-matched (E2). So any edit that does nothing beats them.
- The editor can write into low-contribution neurons (IDEAS S2) or a zero-output column (I3). The random edit, at random locations with the same count and norm, hits live neurons. The editor wins by doing nothing.
- On accuracy the sign flips: random edits doubled it in E2. Chalmers saw 26.7 against 17.3. So the arm has no fixed direction across metrics.
- "Changed-weight count" is undefined for a new module.
- Fix: same mask with shuffled values, and the negated edit. E2's Result 25 supports the norm match on realized change.

**Planted arm: has no floor, ceiling or n.**

- One failed run is weak evidence. If the true success rate is 0.5, one run fails half the time. Five runs all fail 3.1% of the time. At 0.33 you need 8 runs (4.1%); at 0.2 you need 14 (4.4%) [computed].
- With nothing forbidden, the editor may solve a named skill with no donor. It must run with a shuffled donor.
- The comparator can now serve as ceiling. If a trained graft cannot do it, the task has no room.
- Whether a skill is byte-specific is not given. CUTE shows a token model gets most of it from data.
- Planted training is a study in itself: H-Net has no public training loop.
- **A1 is a planted arm with no planting.** Known answer, known ceiling, public weights.

### Missing from FRAME

Better-parent reference. Donor-as-output arm. Run-time mix baseline. Published-recipe baseline. Weights-hidden and replay arms (Q9). Shuffled donor. Identity pair and positive control on the scorer. Registered failing inputs. Cost of the final program in GFLOPs per byte. Retained-skill battery. Training-data budget, now that gradients are allowed. Internet rule. Prompt fixed before the runs, and hint record. Rule on whether runs read each other. Saved prompt, prediction and probability for one right and one wrong instance. A different model reading the artifacts. Thresholds fixed on control data. A held-out model pair.

Logging, from §6's question: for each step keep the tool, arguments, tensors touched, sha256 before and after, realized dev change, forecast and stated reason. That lets a program of thousands of edits be rolled back in groups (Q9).

---

## Q7. Cheapest observation that could stop this direction

**The mix room test (A4): about 1 GPU-h, 0 LLM tokens.**

Measurement. Models: H-Net XL 2-stage (donor); Bolmo-7B-Stage1 (recipient at byte level); Bolmo-1B-Stage1 (same-family second model, size close to H-Net). Text: five disjoint classes of 10 MB each: ordinary web, perturbed text, Chinese, code, CUTE-style prompts. Quantity: bits per byte, with Bolmo's boundary term charged. Fit one mixing weight per class on half the text, read on the other half. Paired bootstrap over documents.

Controls. Identity: a model mixed with itself gains exactly 0. Positive control: `hnet_2stage_XL_code` on code and `hnet_2stage_XL_chinese` on Chinese must fire. Failing input: predictions from shuffled text must get weight near 0.

Stop rule, to fix on the control pair: **on every class, H-Net's mix gain does not exceed Bolmo-1B's** (upper interval at or below 0). Then the only public end-to-end dynamic-boundary model holds no information the recipient lacks, on any class we can name.

Cost [computed, estimate]: about 56 GB of downloads with the two positive-control checkpoints, 15 to 60 minutes for Bolmo at 3,263 to 13,355 tokens/s, about a minute per class for H-Net at 0.7 GFLOPs per byte.

What it stops: I0, I4, I8's boundary swap, and any H-Net donor. What it does not stop: same-index merges (A1, A2) and work on a future H-Net with public weights. A positive result also gives the baseline, a per-class map of the named gap, and the ceiling for Q9.

Already read at no cost: H-Net CUTE below its token peer (Table 2), and a 5.7-point byte-specific CUTE gap (Table 4). These narrow the goal now.

Second-cheapest: A2, about 0.5 GPU-h. If CUTE does not move at any α, byte-trained skill is not in the shared body or the table.

---

## Q8. Ideas

Listed at the top as A1 to A15. Three matter most, in my order. A1 gives the study a real known-answer merge on the user's byte question. A4 gives room and a baseline before any LLM spend. A10 measures the orientation directly.

---

## Q9. If everything is allowed, what did the LLM contribute?

New attack surface from the coordinator's correction. B2.

### What is wrong with §3 item 3 and the §5 comparator

1. **A tool record is not attribution.** 99% of changed weights can be LLM-written while one gradient step gives all the gain. Counting calls or weights says nothing about gain.
2. **Steps interact.** A closed-form solve holds only for fresh upstream activations (Exp 9's v4 to v5 fix). Removing one step can break another. Single-step removal overstates each step.
3. **The labels blur.** If the LLM picks the loss, mask, data and start point of a gradient step, the "gradient" row is partly LLM. If it writes a value by recalling Bolmo's recipe, the "LLM-written" row is partly the literature.
4. **The LLM arm is a superset of the comparator.** It can call `fine_tune()` with the whole budget. So LLM at or above comparator is expected apart from noise, and it cannot refute anything. A win shows less than it appears to.
5. **"Same changed-weight count" is not defined for this comparator.** An ordinary fine-tune changes all weights. If the mask comes from the LLM, the comparator receives the LLM's contribution. If it is random, the comparator is weakened. A new module has no count.
6. **A fine-tune of what?** The recipient alone has no byte input. A merge comparator needs an architecture, and someone must choose it. If the coordinator tunes it, human skill enters that arm. The neutral choice is a published recipe, fixed: Bolmo Stage 1 and 2, Bao, or H-Net Appendix F.
7. **The comparator has no room at published budgets.** A Stage-1-size fit is about 900 GPU-h at O7 scale against p50c's 12.2. At 12 GPU-h the comparator cannot finish, so the LLM wins by default. To give it room, use the 1B step and budgets near ByteChunk's 26 GPU-h or above.
8. **LLM tokens are compute.** The comparator pays none. Report both.

### What to measure instead

Five separate quantities. Do not combine them into one number.

| Quantity | Measure | Cost | Answers |
|---|---|---|---|
| Tool share of gain | Group steps by tool class (LLM-written, closed-form, gradient, program structure). Roll back each subset of groups, with re-solves rerun. 16 dev evaluations per final program. | Forward only | Which tool held the gain |
| Policy value | LLM arm minus tool-mix replay (A9) at equal compute | GPU only for replay | Whether reasoning beat sampling the same calls |
| Weight-access value | Open arm minus weights-hidden arm (A10) | One more LLM arm | Whether reading and writing weights adds anything. **This is the direct test of the weight-space orientation.** |
| Understanding | r(forecast, realized) on each step (A11), against a size-layer-tool regression | About 0 | Whether the LLM knew why |
| Generality | Scripted replay on a held-out pair (A12) | GPU only | Discovery of a method, or a fit to one pair |

Also report recall: a different model names the nearest published recipe for each final program. If the answer is "Bolmo Stage 1", the contribution is recall, and it should be scored against that recipe run as a script.

### Definition of "what works best"

The user's words are high leverage and what will truly work the best. Proposed primary: **held-out skill gain per GPU-h, against the best no-LLM baseline at equal compute, with a paired interval, on a named skill, with a retained battery as a guard.** Three outcomes can all occur and each is a result:

- A no-LLM baseline wins: report that. The mix or the recipe is what works best.
- The LLM wins through tools: the LLM is a good operator of known methods.
- The LLM wins in the weights-open arm over the hidden arm and over replay: weight-space programming added something new.

### Smallest arm set

On the 1B step. Static, no LLM: recipient at best setting, donor, logistic mix. Scripted: published recipe, tool-mix replay. LLM, n = 8 each: open, weights hidden, shuffled donor. The three LLM arms are about 192 GPU-h at 200 passes-equivalent per run [computed]; the scripted arms are extra and depend on the budget chosen. Run A4 and A1's global α first. Together they should cost under 5 GPU-h [estimate] and may change the plan.

---

## Sources

Hugging Face metadata, read 2026-11-05: [Bolmo-7B-Stage1](https://huggingface.co/allenai/Bolmo-7B-Stage1), [Bolmo-7B](https://huggingface.co/allenai/Bolmo-7B), [Olmo-3-1025-7B](https://huggingface.co/allenai/Olmo-3-1025-7B): API, tree per revision, refs, commits, configs, indices, READMEs, safetensors headers by range request.

| Source | Read level |
|---|---|
| Bolmo, https://arxiv.org/abs/2512.15586 | Tables 1 to 4, §3.1.1, §4, §6.1, App. A, C, from the scratch copy |
| `allenai/bolmo-core`, https://github.com/allenai/bolmo-core | `launch_stage{1,2}_7b.sh`, `train_stage1.py`, `OLMo3-7B{,-midtraining,-long-context}.py`, `local_models.py`, `model.py`, in part |
| `modeling_bolmo.py`, `olmo_core/config.json` in the Bolmo-7B-Stage1 repo | Named lines |
| Bao et al., https://arxiv.org/abs/2602.01007 | Tables 3, 10, checked at source |
| PAQ mixing, [Context mixing](https://en.wikipedia.org/wiki/Context_mixing), [reference.org PAQ](https://reference.org/facts/PAQ/puvtoFtK), [Mattern 2013](https://arxiv.org/pdf/1302.2820) | Search summary only |
| MedGemma report, https://arxiv.org/abs/2507.05201 | Search summary only; parent checkpoint not established |
| H-Net, Exp 8, Exp 9, Holter, Issues 4, 5, 8, WSPBench, Beyond Math, Coletti, Chalmers | Through `LIT_bytes.md` and `LIT_surgery.md` at the read levels stated there; not reread |
