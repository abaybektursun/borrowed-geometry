# Critic 2: NEURONLINEAGE SPEC DRAFT v1.1

**v1.1 closes 61 of 73 v1 items and leaves none open, but it should not be frozen: 2 new findings block it.** S4's line E assumes LOW and HIGH are a third of the band, while the pairing can keep about 5–9 % of a layer, so a true map can read `MAP-DOES-NOT-PREDICT` with G-ROOM-S4 passing. The charter's partial and null both hold ‖ΔW₂(n)‖ fixed, so the charter rule reads INDEPENDENT and NO-RELATION at a true relation of 0.6 on synthetic data.

Counts: closure 61 CLOSED, 12 PARTLY, 0 OPEN. New findings: 2 BLOCKS-FREEZE, 18 FIX-BEFORE-CODE, 15 NOTE.

Ranks are the first critic's. BLOCKS-FREEZE: a frozen verdict would be wrong or unreachable as written. FIX-BEFORE-CODE: an instrument defect or an unsettled choice to settle before the module is written. NOTE: record only. **NF3, NF4 and NF5 are S0 items and must land before tag `neuronlineage-s0-v1`, which is the next step in §9.1.**

Read: SPEC v1.1, both reviews, `CLAUDE.md`, `research-spec`, `lerobot_modeling_pi0.py`, transformers `modeling_gemma.py`, repo code at cited lines, banked JSON. No weights, no models, no launches, no repo edits. F was masked before every aggregate. Every simulation here is synthetic arithmetic: it shows a mechanism and its direction, not its size in π0.

---

## 1. Closure

Critic items. An item whose stated defect is gone is CLOSED even if the fix itself has a new defect; that defect is listed in §2.

| item | state | spec | line |
|---|---|---|---|
| B1 | CLOSED | §2.1, §6.3 | C excludes descendants; pairs name real steps |
| B2 | CLOSED | §2.3, §6.3 | ⁺ arms and RiseL read by the rule |
| B3 | PARTLY | §6.3 | scope applies to `L17-ONLY` only |
| B4 | CLOSED | §1.1, §2.4 | PERM carries no verdict |
| B5 | CLOSED | §2.5, §6.3 | NLL primary; a true null lands (§3.4). Positive side: NF1 |
| B6 | PARTLY | §6.1, §6.3 | first lines exist; five gates still disagree |
| F1 | CLOSED | §2.3 | J2a alone, 15 arms |
| F2 | CLOSED | §1.1, §2.4 | stop rule; 3 models, 3M tokens |
| F3 | CLOSED | §2.3, §3 | 10 curve arms; drivers moved out |
| F4 | CLOSED | §3 | actions only after `MAP-PREDICTS` |
| F5 | CLOSED | §6.3, §6.1 | PARTIAL row, G-CEIL-S2 |
| F6 | CLOSED | §2.3 | structured controls exist |
| F7 | CLOSED | removed | G-INDEX gone |
| F8 | CLOSED | §6.1 | one room rule; G-DOSE step stated. Range: NF11 |
| F9 | CLOSED | §0.3, §2.4 | repo pole, r_win, T7 |
| F10 | CLOSED | §4 | folds by `i`, no window spans folds. Order: NF10 |
| F11 | CLOSED | §2.4 | shared poles, percentiles, energy-weighted mean |
| F12 | CLOSED | §2.6 | prefix-shell read, X5 |
| F13 | CLOSED | §6.3 | PORT-ROUNDING |
| F14 | CLOSED | §2.1, §9.1 | tag first, L15–16 per tensor, S0 dry-run |
| F15 | CLOSED | §1.1, §6.3 | S0 labels have rows; NO-MOTION added |
| F16 | CLOSED | §2.6 | x_t, seeds, `.grad` None |
| F17 | CLOSED | §6.1 | within random group |
| F18 | CLOSED | §2.6 | first-order restore, signed set sum |
| F19 | CLOSED | removed | ρ_use gone; Ũ kept in §2.6 |
| F20 | PARTLY | §2.5 | map and baseline done; arm-level read dropped |
| F21 | PARTLY | §2.5 | pairing done; "activation rate" undefined; yield NF1 |
| F22 | CLOSED | §2.5 | unpaired thirds at equal count. Signs: NF16 |
| F23 | CLOSED | §6.3 | frozen action rule |
| F24 | PARTLY | §2.4 | f added, but scaled by the write it must not carry |
| F25 | CLOSED | §11.2 | commit point, precedence, unscored branch |
| F26 | CLOSED | various | every listed choice settled or removed |
| F27 | CLOSED | §9.2, §9.5 | pins and REUSED status corrected |
| F28 | CLOSED | §2.4, §6.4 | trigger from budget rate; batch 4 now shrinks memory |

Verifier WRONG items.

| item | state | spec | line |
|---|---|---|---|
| A04 | CLOSED | §0.2 | `lacuna_text_b` |
| A06 | CLOSED | §0.2 | shell column |
| A26 | PARTLY | §2.3 | G fixed in §0.2; D line still carries 0.095 |
| A27 | CLOSED | §2.3 | 3.83 points |
| A28 | CLOSED | §6.2 | 0.026–0.028 |
| A29 | CLOSED | §0.2 | 24.40, 0.270, 1.84e20 |
| A30 | CLOSED | §5 | 0.270 |
| A31 | CLOSED | §6.1 | own-embed anchor |
| B03 | CLOSED | §9.2 | `revision=` added |
| B07 | CLOSED | §0.3, §9.2 | full head |
| B10 | CLOSED | §9.2 | line 145 |
| B13 | CLOSED | §9.2 | `gestalt_field.py` |
| B20 | CLOSED | §9.2 | NEW copy |
| B22 | CLOSED | §9.5 | `35339d31e53d` |
| B23 | CLOSED | §11.1 | line 619 |
| B25 | CLOSED | §2.1 | tensorstore in the job |
| C03 | PARTLY | §12 | S2 row does not cover its own 20/s |
| C04 | PARTLY | §12 | S4 row low |
| C06 | CLOSED | §2.4 | h design fits (§3.1) |
| C08 | PARTLY | §6.4, §12 | rate unmeasured, count omits Gaussian rows |
| C17 | CLOSED | §2.1 | normalizer |
| C18 | CLOSED | §6.3 | named pairs |
| C19 | CLOSED | §4 | path |
| C21 | CLOSED | §4 | cut per fold |
| C28 | CLOSED | §9.3 | 13 jobs |
| D02 | PARTLY | §12 | 14 arms against 15 in §2.5 |
| D03 | CLOSED | §6.1 | one room rule |
| D04 | CLOSED | §7 | wording fixed |
| D05 | CLOSED | §9.4 | S3 not sealed |
| D06 | CLOSED | §5 | 54 |
| D07 | PARTLY | §6.3 | see B6 |
| D08 | PARTLY | §1.1 | DOES-NOT-COUNT has a row only in S1 |
| D09 | CLOSED | §6.1 | all gates in the table |
| D10 | CLOSED | §0.3 | listed names gone. New collisions: NF30 |
| D11 | CLOSED | §0.3 | U1, U3, U3c defined |
| D14 | CLOSED | §0.3 | cites §1.1 and §6.4 |
| D16 | CLOSED | §2.4 | a_offdiag is an arm |
| D17 | CLOSED | removed | G-INDEX gone |
| D18 | CLOSED | §2.6 | 8 frames, t = 0.5 |

### PARTLY in detail

- **B3.** `L17-WHOLE` has no scope, so "text returns" can be written on RFP alone. NF8.
- **B6, D07.** Five gates act differently in §6.1 or §6.4 than in §6.3. NF13.
- **F20.** The critic asked for r read in the LOW and HIGH arms on 200k tokens. v1.1 drops this with no stated reason. G-REALIZED is a sum of single-neuron first-order terms, so writes across B* acting together are never read. *Fix:* in J4b, read ‖stream(arm) − stream(PG1)‖ at the last layer of B* for LOW and HIGH on calibration tokens.
- **F21.** "activation rate" is a pairing covariate with no definition (NF12). Yield: NF1.
- **F24.** f(n) was meant to be a property of the neuron. §2.4 scales it by that neuron's own hop-2 write. NF2.
- **A26.** §2.3 says "MMLU cloze on D has room 0.095". 0.095 is the 14,042-item number, F included. On D the bank gives 0.1106. NF9.
- **C03, C04, D02.** Budget rows. NF28.
- **C08.** NF21.
- **D08.** NF6.

---

## 2. New findings

### BLOCKS-FREEZE

**NF1. §2.5, §6.3 S4. E is not tied to the set that is written, so `MAP-PREDICTS` may be unreachable and `MAP-DOES-NOT-PREDICT` fires on a true map.**

- E = D_B*/6 is justified in §2.5 as "half of an additive third of the band's effect". LOW and HIGH are not a third of the band. They are what survives a 0.25 SD caliper on four covariates.
- `log realized` is close to a function of the map. With unchanged down weights and equal scale, realized² ≈ ‖d‖²·Var(a)·2(1 − r). The caliper fixes realized and e, so a LOW–HIGH pair can differ in r only through ‖d‖, which is not a covariate.
- Synthetic, one layer of 16,384, realized built from that formula:

| Spearman(1 − r, m₂) | covariates | paired share of layer | log‖d‖, LOW − HIGH |
|---|---|---|---|
| +0.29 | m₂, e, rate, realized | 0.094 | −1.65 SD |
| +0.59 | same | 0.074 | −1.50 SD |
| +0.79 | same | 0.046 | −1.38 SD |
| +0.29 | m₂, e, rate | 0.234 | +0.01 SD |
| +0.79 | m₂, e, rate | 0.076 | −0.03 SD |

- A reduced form with stronger coupling gave 1.5–5 %. So the design can shrink to a small share and also adds a ‖d‖ difference nobody matched.
- Additive arithmetic. With share s of the band, Δ ≥ D/6 needs k_LOW − k_HIGH ≥ 1/(6s), k being per-neuron cost in units of the band average: 0.51 at s = 1/3, 0.83 at 0.20, 1.67 at 0.10, 3.33 at 0.05. Those LOW and HIGH already have equal realized writes.
- G-ROOM-S4 cannot catch this. hw(RAND₁ − RAND₂) falls as the set shrinks, so a smaller set passes more easily. §8 says "RAND sets show the real scale", but no rule reads RAND's mean effect; only its spread sd_R.
- Also: E and the G-CEIL-S4 ceiling use D_B* from test windows at BOS + 512, while Δ and its hw are on WV at BOS + 1023. Same units, nats per predicted token. Different split and context length. The rule does not say which D_B* or which hw.

*Fix:* set E := ½·(mean_i NLL(`PG1[RAND_i←PI0]`) − NLL(PG1)) on WV at `--phase s4-room`, with `NO-ROOM` if E < 2·hw(RAND₁ − RAND₂). Take the G-CEIL-S4 ceiling from B* on WV. Replace the pairing by bottom and top thirds of r_own residualized within layer on (log m₂, log e, rate, log realized, log‖d‖), with G-RELIABLE read on the residual.

**NF2. §2.4 T4, Bins, J3b, §6.3 S3. The charter rule holds fixed the quantity it tests.**

- f(n) comes from a_gauss, whose rows have each neuron's ε‖Δgate(n)‖, ε‖Δup(n)‖. So f is a function of the hop-2 write size, and it enters the partial for ρ_job and ρ_w.
- The bins are quintiles of log‖ΔW₂(n)‖, and §2.4 uses them for "null permutations". Permuting m₁ inside quintiles of m₂ keeps almost all of the relation in the null. Critic B4 asked for that bin for PERM's π, not for a rank null.
- Synthetic, 98,304 neurons, frozen rule, labels read as stated:

| true relation | ρ_w partial | null mean | label | ρ_job, spec | ρ_job, fix | label, fix |
|---|---|---|---|---|---|---|
| 0.0 | 0.005 | 0.003 | NO-RELATION | +0.006 | +0.012 | does not fire |
| 0.3 | 0.116 | 0.124 | NO-RELATION | +0.006 | +0.184 | fires |
| 0.6 | 0.277 | 0.282 | NO-RELATION | +0.010 | +0.366 | fires |

- §11.1's prior on jobs is INDEPENDENT. As written, that prediction lands whatever the weights are. CLAUDE rule: a condition with no range cannot fail.

*Fix:* f(n) = r_n at rows of norm ε·‖w(n)‖ for one fixed ε, with no ΔW in it. Rank nulls use 25 bins (log‖w‖ × log e). π_s and matching keep the 125.

### FIX-BEFORE-CODE, before tag `neuronlineage-s0-v1`

**NF3. §6.3 S0 `port`.** PORT-UNCHECKED comes third in the chain. If J0b read nothing, "every key" is true on an empty list and the script returns PORT-EQUAL. A partial read returns it too. *Fix:* PORT-UNCHECKED first, and assert the compared key count equals π0's backbone count.

**NF4. §6.3 S0 `graph`.** `NO-MOTION if L16 up_proj res <= 1e-2`. The one banked trained-film read is U3c, L16 up rel 0.00408 against pt-224 (`plenum_census_fix → cells[u3c]`). So on that scale NO-MOTION fires and `GRAPH-HOLDS`, the §11.1 prior, cannot be reached. §1.1 then says "not tested". v1's line was 1e-3 and the critic's fix used 1e-3. A mixed result across the two pairs also has no rule. *Fix:* NO-MOTION if res ≤ 3e-3 in either pair, between the N17 line 2e-3 and the banked 0.0041.

**NF5. §2.1, §6.3 S0.** "two `ft-*`" are not named, and no candidate has a revision pin, while S0 does not read G-PIN. *Fix:* name the two (the audit's ranges suggest `ft-scicap` and `ft-textvqa`), pin every candidate's commit, and add G-PIN to S0's first line.

### FIX-BEFORE-CODE, verdicts and instruments

**NF6. §1.1, §9.1. S2 DOES-NOT-COUNT has no next action.** G-PRE routes to P-PRE. G-RANGE-S2, G-CEIL-S2 ("shell defect"), G-SAMPLE and G-READOUT route nowhere. §9.1 step 3 then continues to S-C, so up to 10.5 GPU-h run on a shell the gate just rejected, and D_b for S4 comes from that same job. S0 DOES-NOT-COUNT has no row either. S4 and S5 are covered only by §9.1 "go to step 7". *Fix:* one row: "S0 or S2 DOES-NOT-COUNT: fix once on a fresh prefix, rerun, then STOPPED(gate)".

**NF7. §0.3, §2.3. Wrong sign on `PG1[N17←PI0]⁺`.** ⁺ adds δ₁₇ = mean(PG1) − mean(PI0) everywhere. In a PI0 host that moves the stream toward PG1, which is right. In a PG1 host it moves the stream further from π0's mean, so the arm does not test an offset. Its only reader is G-CEIL-S2. *Fix:* ⁺ moves the stream toward the swapped-in tensors' parent: +δ₁₇ in a PI0 host, −δ₁₇ in a PG1 host, with a dry-run test of the sign.

**NF8. §6.3 S2, §1.1, §11.2. `L17-WHOLE` is unscoped.** It writes "text returns" and forecasts LAST-LAYERS, though §11.2 says the forecast keys on the label scoped by cloze, and §2.3 reads cloze on `PI0[LAYER(17)+norm←PG1]` under "Decides scope" while no rule reads that arm. A read of 0.55 by copying without binding fires it, the B3 world. *Fix:* the same scope line on cloze RiseL, and only the (READING+RECALL) form maps to LAST-LAYERS.

**NF9. §2.3, §6.1. Cloze scope has a wrong room number and no floor or ceiling.** The scope line itself is reachable. On banks, D: PG1 0.3498, π0 0.2392, gap 0.1106 [0.0955, 0.1266], half-width 0.0156, discordance 0.41. It needs Rise ≥ 0.0709, PI0† ≥ 0.310, which is 0.64 of the gap. But PG1 there is base-embed, the OWN-EMBED value has no bank, and no gate bounds cloze_gap. A small gap makes the line trivial; repo rule 1 requires a floor and a ceiling. *Fix:* correct 0.095 to 0.111; add G-RANGE-CLOZE, gap in [0.05, 0.20] else scope reads (READING); cloze Rise ≤ gap + 2·hw.

**NF10. §4. "First 300,000 tokens of a fold" in file order is not a sample of the corpus.** `neurons_corpus.py` writes band 1 of every shard in shard order. Computed from `doc_offsets.npy` and the manifest (gemma3 offsets, document cap 20,000):
- Every fold's test tokens sit in band 1 of the first 13–18 of 50 directories, all `common_crawl`, `adult_content` through `games` or `health`.
- None comes from `stack_edu`, `olmocr_science_pdfs` or `finemath` (20.7 % of capped tokens), nor from `science`, `software`, `literature`, `politics` or `religion`.
- Calibration sits in directories 13–20 (`health`, `history_and_geography` in fold 0). So e, the bins, τ and the per-id means are fitted mostly on other topics than the test.
- All 10 folds share this, so the jackknife cannot see it.

*Fix:* order each fold's documents by `sha1(str(i))` before concatenating.

**NF11. §2.4, §6.1 G-DOSE has no room in its new form.** a_gauss moved to one layer, with no compounding, and r near 1 is quadratic in ε. The step 0.25 → 0.5 is about 0.2 of 1 − r(ε = 1), so "each step ≥ 0.02" needs Med(ε = 1) ≤ about 0.90. Banked rel at L0–16 (`plenum_census_fix`): gate 0.44–0.64, up 0.35–0.54.

| effective rel, gate, up | Med at 0.25, 0.5, 1 | step 1 | pass |
|---|---|---|---|
| 0.50, 0.45 | 0.986, 0.945, 0.813 | 0.041 | yes |
| 0.25, 0.22 | 0.996, 0.986, 0.946 | 0.011 | no |
| 0.25, 0.22, gate offset −2 | 0.994, 0.977, 0.911 | 0.017 | no |

Effective rel is rel divided by how much harder trained rows excite h than random rows do. Gate rows have stable rank about 100 of 2,048, so that factor is above 1 and 2 is plausible. A fail sets every band to `NO-DYNAMIC-RANGE`, and the charter to DOES-NOT-COUNT, on a working instrument. *Fix:* pass = strict fall at each step beyond the jackknife half-width, and Med(0.25) − Med(1) ≥ 0.02.

**NF12. §2.4, §2.5. "active tokens" and "activation rate" are undefined.** a = act(g)·u is almost never exactly 0, so x > 0 on about half of all tokens and "under 500 active tokens" filters nothing, including poles whose gate is closed on every token. *Fix:* active := x ≥ 1e-3 of the layer's median pole maximum; rate := active count / tokens.

**NF13. §6.1 and §6.4 against §6.3.** Every one of the 24 gates is read by some verdict; G-FIT-ACT only as a stamp. Six disagree:

| gate | §6.1 or §6.4 | §6.3 |
|---|---|---|
| G-SEAL | stamped SEAL-BROKEN, numbers exploratory | S4, S5: DOES-NOT-COUNT |
| G-USE | P-USE, label `NOT-SEPARATED` | S5: DOES-NOT-COUNT |
| G-PRE | P-PRE continues on a PG1 RFP miss | S2: DOES-NOT-COUNT |
| G-DEAD | "S4 excludes it" | S4 does not read it; no rule if B* fails |
| G-PLANT | "S3 stops" | "stamped with any failed gate" |
| G-G0 | "one batch per job" | S5 omits it, though J5a uses a matrix-product a_restore |

*Fix:* pick one side per row. Suggested: G-SEAL stamps; G-USE reads P-USE's label; G-PRE reads passed after P-PRE; B* is chosen among bands passing G-DEAD; add G-G0 to S5.

**NF14. §6.3 S5. The text clause is against zero, with no floor.** `NLL(PI0†) − NLL(PI0†[LOW-IDLE←PG1]) CI lower > 0` fires on any gain. No random set is read on text, and at 30 nats a tiny gain clears zero. §1.1 then writes "gives text back". CLAUDE rule 3 forbids a comparison to zero. *Fix:* add `PI0†[RAND-A_i←PG1]`, and require gain above their mean with CI lower > 0 and gain ≥ E.

**NF15. §6.3 S4.** `MAP-PREDICTS` requires Δ ≥ 2 sd_R. `MAP-OPPOSITE` does not, so set-to-set spread alone can write "High-retention neurons cost more". *Fix:* add Δ ≤ −2 sd_R.

**NF16. §2.5, §6.3.** Δr, Δcos and Δmass are never defined. For m₂ the expected direction is opposite to r_own and cos_w, so one wrong sign flips WIN-OVER-MASS. *Fix:* Δmass = NLL(top m₂) − NLL(bottom m₂); Δr and Δcos = NLL(bottom) − NLL(top).

**NF17. §0, §9.1, §9.2. Code order against freeze.** §9.1 step 2 writes S1–S2 code, then the user tags freeze. §9.2 requires `neuronlineage_dryrun` to cover "every instrument and every registered failing input". Steps 4–6 have no code step. So either the dry-run is not green at freeze, or S3–S5 code is written after it. *Fix:* all code before the freeze tag, or a second tag `neuronlineage-freeze-s3` before J2b.

**NF18. §6.1, §6.4 P-ACT10.** G-ACT10 failing routes to P-ACT10, whose text covers only "frames cannot be rebuilt". Its replacement compares our integrator with `sample_actions`, which cannot detect a stack mismatch. A real miss would be replaced by a check it passes. *Fix:* frames rebuilt and max abs > 1e-3 → STOPPED(G-ACT10).

**NF19. §10, §6.1.** S1 reads G-SAMPLE, §9.1 says "open samples", and §10 lists no S1 file, so the gate passes on nothing and its failing input cannot fire. *Fix:* add S1 samples: frame id, prompt as tokenized, first 3 action steps per arm, the max element difference.

**NF20. Choices the executor still cannot settle.** One line each:
- §2.3: π in `PG1 + π(ΔW₂)`. Bins come from J3c, after J2a. State uniform π, seed 1337.
- §2.5: `log m₂`: which side, or the sum. State both sides as two covariates.
- §2.5: caliper: per covariate or Euclidean. State per covariate.
- §2.5: RAND draws with or without replacement. State without; drop and count.
- §2.6: "B-matched energy" is undefined. State the bin of e within layer.
- §2.6: J5b noise count. State 4, as J1b.
- §6.3: `mean_i D(RAND-A_i).lo`: mean of bounds or bound of the mean. State bound of the mean.
- §1.1: S1 `ACTION-CHANGES`: "find the path" has no procedure. State STOPPED(S1), differing elements reported.
- §6.4 P-OBS: if coffee passes, do J5a and J5b move to it? J1a banks one dataset. State one answer.
- §6.4 P-USE: RAND-A count without the split, and HIGH is not in §2.6's arm list. State LOW's count; add HIGH.

### NOTE

**NF21. §12, §6.4.** 14 is right for the 7 weight-on-stream arms. a_gauss adds 2 more, or 6 if each ε is a fresh draw. Rate: forwards plus products need about 15–16e9 MAC per token, 0.75–1.6 ms at an assumed 1–2e13 MAC/s. 14 pairs × 6 statistics need about 350–450 element operations per neuron-token, 1.0–4.4 ms at an assumed 3e10–1e11 elements/s. So 170–570 tok/s, and 350–555 is the upper half. P-THROUGHPUT catches it. "fp64 sums" must mean fp32 within a batch and fp64 across batches. *Fix:* write 16; state 170–570 until the smoke.

**NF22. §2.4 memory.** It fits. At batch 8, layer 0: 14 GiB models, 6.75 h, 13 activations, 4 held g and u, about 3 GiB transient: about 41 of 44.7 GiB. Batch 4: about 27. "2.4 GiB" is 2.25 GiB (2.42 GB). `Hist` is 3.5 GiB per arm, 46 GiB of RAM for 13 arms in calibration. *Fix:* say whose τ r_clip uses; a_P's τ on both sides removes this.

**NF23. §2.4 a_gauss.** The match is per neuron on row norm only, input side only. Realized size is unmatched, which is repo rule 8. *Fix:* report ‖Δa_gauss‖/‖Δa_own‖ per band in T3.

**NF24. §6.3.** FALL-NOT-SPECIFIC and OFFSET change no action in any branch. *Fix:* state what each does to the written sentence.

**NF25. §2.4.** a is correct: `act_fn(gate_proj(x)) * up_proj(x)`, no bias, on `post_attention_layernorm` output, and `gelu` is normalized to `gelu_pytorch_tanh` in `GemmaConfig`. a_own and a_up are well defined. "Upstream" includes layer ℓ's own attention and norm. *Fix:* say so in T2.

**NF26. §2.4.** A pole alive in PG1 and dead in π0 leaves Med, so hop 2 loses its largest losses, and G-DEAD reads GEMMA and PG1 only. *Fix:* report that share beside Med.

**NF27. §1.1 stop.** The stop at `L17-ONLY(READING+RECALL)` is sound: both directions at 0.70 g, cloze cleared, S1 passed, forecast committed first. PI0† is read in the bare shell only, so the sentence carries that shell.

**NF28. Budget.** J2a is 278,136 prompts: 1.9 h at 41/s, 3.9 h at 20/s, plus about 0.6 h, so 2.5–4.5 GPU-h against a 2.5–3.5 row that quotes 20/s. J4b is 15 arms, not 14: about 1.25 h NLL at 900 tok/s on my estimate of 270,000 WV tokens, plus 137,424 prompts, so 2.2–2.8 GPU-h against 1.5–2. Decisive piece: "under 4" in §3, "under 4.2" in §12. C1 says 9 curve arms; §2.3 has 10. Totals still fit the 20 GPU-h ceiling.

**NF29. Stale names.** `graph_ok` in §2.1 has no §6.3 object. U1 step 1, U3 step 512, U3c, v044 and `pi0_libero_base` are read by no rule. `MASS` ratio in §6.2 is G-REALIZED.

**NF30. Collisions.** `P17` (tensors) and `P(17)` (arm). `N17` and claim ID N17 in `CLAIMS.md` (IDs N1…). T(k) and T1–T7. P(k), P1–P3 and P-xxx. D (items), D_b (nats), D(arm) (action units). u (up) and u_j. *Fix:* rename at least `P(k)` and the claim IDs.

**NF31. Undefined.** C0, E3 and Q3 are used and never defined. δ₁₂ has no stated token set. δ₁₇ and the second corpus are both on wikitext train with no stated split.

**NF32. §6.1.** G-STACK compares a `dtype=torch.bfloat16` harvest load with a `dtype: float32` policy, so 1e-3 on logits fails from rounding. P-STACK is benign. The §6.1 heading says every failed gate changes the label; G-EAGER and G-STACK do not.

**NF33. §11.** T5 and T7 have no grid row. The charter prior "before the partial is applied" has no rule. ρ_w has two sides and one label.

**NF34. §1.2, §1.1.** H-PREFIX-WRITE has no refuting observation; `PARENT-FOUND(C)` is one. "Set in an earlier robot stage" assumes a direction that equality does not give. `PARENT-NEAR` adds a host with no budget line.

**NF35. §2.5.** Room is tested on the largest D_b only, so a narrower band with room is not tried. If B* = B3, NLL above ln(256,000) = 12.45 nats measures overconfidence as much as lost text.

---

## 3. Answers to the questions asked

### 3.1 Lockstep, §2.4

| question | answer |
|---|---|
| a from h correct | yes, NF25; G-G0 tests it |
| a_up, a_own defined | yes; note "upstream" scope, NF25 |
| memory | fits, NF22 |
| 14-matmul estimate | count omits Gaussian; range is the upper half, NF21 |
| a_gauss per-neuron match | row norm yes, realized no, NF23; and it breaks the charter, NF2 |
| 500 active tokens | "active" undefined, NF12 |
| shared non-dead poles | workable from fold sums; survivors, NF26 |

### 3.2 S2 rule, §6.3

- Exhaustive: yes, through PARTIAL.
- Order: correct. L17-WHOLE follows L17-ONLY as intended; the later branches are disjoint.
- Reachable at gap 0.384: `L17-ONLY` needs PI0† ≥ 0.546 and `PG1[N17←PI0]` ≤ 0.338. `TWO-SITES` needs all four PI0 arms ≤ 0.338. Both reachable. `BODY` and `NON-ADDITIVE` need `PG1[N17←PI0]` ≥ 0.546, nearly unreachable given latloc and ERLANGEN X. That does not harm the rule.
- A copy without binding reads 0.50, Rise 0.25, 0.65 g: PARTIAL, not L17-ONLY.
- FALL-NOT-SPECIFIC, OFFSET: no action changes, NF24.
- Cloze scope: reachable, NF9.

### 3.3 Stop

Sound, NF27.

### 3.4 S4 rule

- E: not tied to the set, NF1.
- True null at D near 1.3 nats: yes. E = 0.22. At hw(Δ) = E/2 = 0.11, a true Δ = 0 lands inside with probability 0.95. On about 250 WV windows (my estimate) that needs paired window SD ≤ about 0.89 nats. No bank saves per-window losses (`per_window` is computed in `erlangen_c6b.py` but not written), so this cannot be checked before the run.
- The same label also fires on a true map, NF1.
- Gaps between labels: none. UNRESOLVED catches the rest. Asymmetry: NF15.
- WV against J2a's windows: same units, different objects, NF1.
- Pairing when r_own correlates with m₂: NF1.

### 3.5 S5 rule

Action clauses are reachable if Ũ separates. The text clause fires too easily, NF14. `MAP-PREDICTS` as the condition leaves no fork from S4 to S5; forks sit inside P-USE and P-OBS, NF20.

### 3.6 §1.1 against §6.3

Every S1–S5 outcome label has a row, except DOES-NOT-COUNT in S0, S2, S4 and S5, NF6. INDEX-HELD and the stamps have none, which is acceptable once NF24 is settled. Gates: NF13.

### 3.7 Counts that check out

13 jobs and 13 wrappers. J2a 15 arms. J2b 10. 7 × 2 = 14 products. 54 matrices. D 26,356 prompts. RFP-A 8,000. 589,824 poles. J5b 6 arms. 3.0M + 0.5M + 0.5M tokens. Stage rows sum to 9.4–14.7 GPU-h, matching "9–15". Parent counts 6 B, 28 F, 9 N, 68, 39, 4.
