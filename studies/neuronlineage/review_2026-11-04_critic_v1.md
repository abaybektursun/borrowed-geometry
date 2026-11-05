# Critic review: NEURONLINEAGE SPEC DRAFT v1

**The draft should not be frozen: 6 findings block it, and a design at about 6–9 GPU-h decides more than the 18–21 GPU-h draft.** The S0 script returns a false parent when the public graph holds. S2 concludes about L0–16 without reading the arm that tests them. PERM has no input that makes its label fail. S5's true null reads something other than MAP-DOES-NOT-PREDICT half the time or more at its own room line.

Counts: 6 BLOCKS-FREEZE, 28 FIX-BEFORE-CODE, 9 NOTE.

Ranks. BLOCKS-FREEZE: a frozen verdict would be wrong or unreachable as written. FIX-BEFORE-CODE: an instrument defect or an unsettled choice to settle before the module is written. NOTE: record only.

Read: SPEC, AUDIT, LITERATURE, `research-spec` skill, repo `CLAUDE.md`, RELEARN SPEC (§0–§6.3), lerobot `modeling_pi0.py`, openpi sources in the scratchpad, repo code at the cited lines. Numbers come from banked JSON (`lacuna_text_{a,c}`, `e2_geometry`, `u1cfg.json`, MENDELEEV metrics). F items were masked before any aggregate. No weights, no model, no training loop. Appendix A has the checks, one of which is synthetic-tensor arithmetic and proves nothing about π0.

**What is good.** S0 then S1 then the N17 pair is the right order. N17 is correctly defined (§5 below). F stays sealed, the fold split and the frame split are sound, and S5's sets are hashed before sealed reads. Nearly every gate has a registered failing input. PERM keeps singular values and input directions, which is the correct instinct, and §8 already names its weakness.

---

## 1. Leverage

| stage | predictive | novel | practical | changes a decision? | action |
|---|---|---|---|---|---|
| S0 | none, exact check | high: no public read of π0's L17 or parent | high: fixes the objects | yes | keep, fix B1, F13–F15 |
| S1 | low: code read predicts it | low | high: makes "exactly zero action change" quotable | yes | keep |
| S2 N17 pair | medium: W is a real prediction; X is near-certain | high | high if W is high: text returns at zero action change | yes | run first, alone (F1) |
| S2 T, P, T⁺ curves | none | medium: `1b-pi0_graft` never ran | none | no verdict reads them | cut to 12 arms (F3) |
| C0 | low: expected trivial positive | medium | low | no | keep, CPU is cheap |
| S3 r map | low: descriptive | medium: coarse claim taken, per-pole number new | none | feeds S5 only | keep at 3M tokens (F2) |
| S3 PERM label | low | low until PERM can fail | none | none (§3: "gates next: no") | replace (B4) |
| Charter | low | medium | none | no row in §1.1 | report, add covariate (F24) |
| S4 | low to medium | medium: first honest observation read | low | only J5c | gate it (F4) |
| S5 text | high: the only held-out intervention | medium | medium | yes | keep, fix B5, F20–F22 |
| S5 action row | low | low | high if it had a rule | no rule exists | F23 |
| S6 | none | medium | none | no | cut (F3) |
| RELEARN forecast | medium, conditional on an unscheduled run | low | none | none now | F25 |

**Relabels.**
- The X leg is mostly known. latloc Arm 3 put the intact gemma-2b stream through π0's L17 and read floor: ΔRF L16 0.005 [0.000, 0.015]. ERLANGEN X reads 30.39 nats with π0's MLP L12–17 in PG1. So X near g is the expected result, and BODY is close to unreachable. W is the decisive number.
- A high S3 diagonal is TESSERA's 93–98 % at finer grain, and 2509.00328 and 2606.19297 at coarser grain.
- Falling retention with depth is 2007.07400.

**F1. FIX-BEFORE-CODE. §3, §9.1.** §3 calls S0, S1 and the N17 pair the cheapest decisive piece, then §9.1 places the pair inside a 46-arm job. *Fix:* J2a alone: 4 hosts, N17 pair, T(17), T⁺(17), the two N17⁺ arms of B2, the 3 body writes for B*. About 14 arms, 2 GPU-h. G-PRE passes here before any other arm is spent.

**F2. FIX-BEFORE-CODE. §1.1, §3, §2.4.** S3's three label rows are sentences, not actions, and S5 reads fold A's r_n whatever S3 says. The skill says not to run an experiment whose null and positive lead to the same next action. If S2 reads L17-ONLY, the study also continues unchanged at about 12 more GPU-h. *Fix:* after L17-ONLY, stop and report; S3–S5 become a separate user decision. Otherwise run lockstep on GEMMA, PG1, PI0 only, at 3M tokens. A pole active on 1 % of tokens still gets 30,000 active tokens. Cost falls from 5–6 to about 1–1.5 GPU-h.

**F3. FIX-BEFORE-CODE. §2.3, §2.7.** 27 curve arms enter no verdict except T(17) and T⁺(17). S6 has no verdict and imports nothing. *Fix:* T and P at k ∈ {17, 16, 12, 6, 0}, T⁺ at k ∈ {17, 12}: 12 arms against 27, saves 2–2.6 GPU-h. Move S6 to a successor.

**F4. FIX-BEFORE-CODE. §3.** S4's only consumer is J5c. If S5 reads NO-ROOM or S2 reads L17-ONLY, S4 feeds nothing and the prior is "no basis". *Fix:* run J4b only if S5 has room.

**Cheaper and better design.**
1. S0, fixed: 1.75 instance-h.
2. S1 plus J2a: 2.5 GPU-h. This settles L0–16 by intervention, sets the S5 room and the readout scope.
3. C0 on CPU; lockstep of 3 models with own-layer terms (B4): 1–1.5 GPU-h.
4. S5 with an NLL primary and maps r_own, weight cosine and mass: 2.5 GPU-h.
5. S4 only if a consumer remains: 2–3 GPU-h.

Total 6–9 GPU-h. It resolves a threat the draft leaves as a stated limit (own write against upstream drift) and gives S5 a reachable null.

---

## 2. Do the hypotheses predict opposite outcomes? Worlds, room, gates

**B2. BLOCKS-FREEZE. §6.3 S2, §1.1.** TWO-SITES says "L0–16 also hold it there", but the rule reads W, a restore of N17 only. T(17) and T⁺(17) are never read.
- *World 1.* L0–16 are intact. L17's `k_proj` moved (rel 0.538, a −1.00 at r = 64). PG1's q on π0's k mis-scores, and PI0† stays at 0.30. W.hi ≤ 0.30 g fires. The sentence is false, because the holder is P17.
- *World 2.* L0–16 are intact but the stream has a mean offset (REALIZEDNULL: 95 % of a zero ablation's cost). T⁺(17) would show it. No rule reads it, and no mean-fixed arm exists for N17 in either direction.

*Fix:* add `PI0†⁺` and `PG1[N17←PI0]⁺`, with δ₁₇ at the input of L17. New rule, in order:
- L17-ONLY: X.lo ≥ 0.70 g and W.lo ≥ 0.70 g.
- L17-WHOLE: X.lo ≥ 0.70 g and max(R, R⁺).lo ≥ 0.70 g, with R = acc(T(17)) − acc(PI0). The action path is then in play.
- TWO-SITES: X.lo ≥ 0.70 g and max(W, W⁺, R, R⁺).hi ≤ 0.30 g.
- BODY: X.hi ≤ 0.30 g and W.hi ≤ 0.30 g.
- NON-ADDITIVE: X.hi ≤ 0.30 g and W.lo ≥ 0.70 g.
- PARTIAL otherwise.

**B3. BLOCKS-FREEZE. §6.3 S2, §1.1.** RFP's label overrides cloze, and cloze cannot agree.
- RFP is a read from context. Two of four choices are in the passage (`read_from_passage.py:_make_item`), so a copy with no binding reads 0.50, W = 0.25 = 0.65 g. That is just under the 0.70 g line.
- *World.* Token identity survives in the residual stream, PG1's L17 reads it, PI0† reads RFP 0.55, cloze stays at floor. L17-ONLY fires, READOUTS-DIFFER is stamped, "RFP's label stands", and the claim "π0 lost its text capability" is retagged on a passage read alone.
- Room on G items, from the banks: PG1 0.352, π0 0.244, g 0.108 [0.078, 0.136], half-width 0.029. L17-ONLY on cloze needs Ŵ ≥ 0.104. TWO-SITES needs Ŵ ≤ 0.004. Anything between is PARTIAL, so READOUTS-DIFFER will fire from power alone. G-RANGE-S2's 0.20 would also fail this g, yet the rule is applied to it.

*Fix:* read cloze on all of D in J2a's N17 arms (half-width about 0.015 by √n; lines 0.091, 0.017). This needs D∖G unsealed, which B5's NLL primary allows. State the label's scope: L17-ONLY(RFP) unless cloze W.lo ≥ 0.50 g. Only the scoped form may write "reading from context", and only the cloze-cleared form retags the capability claim.

**F5. FIX-BEFORE-CODE. §6.3 S2.** X.hi ≤ 0.30 g with W.lo ≥ 0.70 g reads BODY, "N17 is not the cause", although restoring N17 fixed π0. PARTIAL has no row in §1.1. W and X have no ceiling: W > g, or X > g, means a shell defect, not a stronger result. The `if` line has no else-branch. *Fix:* B2's rule; a PARTIAL row; a does-not-count branch at W or X above g + 2·hw.

**F6. FIX-BEFORE-CODE. §2.3.** "N17 holds the text loss" claims a set is special, and X has no structured control. Any write of that size at the last layer may reach floor. CLAUDE instruments rule 3 requires one from the same operator. *Fix:* add `PG1 + π(ΔW₂ on N17)` and one matched Gaussian N17 arm. If these read like X, X says the last layer is fragile, not that π0's write is specific.

**S3 world.** Training kept the network self-consistent over 17 layers. PERM's stream decorrelates through layers and through attention it was never fitted to. ABOVE-PERM fires although S5 shows the map predicts nothing. See B4.

**S4 world.** Prior is UNRELATED, so check SHARED and REPURPOSED. U scales with ‖d(n)‖² and robot variance. Dense token-locked neurons have high r_n and high U: SHARED fires with no shared job. Vision-only neurons have low text reliability, so r_n is low and U is high: REPURPOSED fires. See F19.

**S5 world.** LOW selects rotated rows, HIGH selects scaled rows. Pearson ignores scale, and a rotation does more output change per unit mass. MAP-PREDICTS fires, and a free weight cosine would have done the same. See F20.

**Room, by rule.**

| rule | line | reachable? |
|---|---|---|
| S2 RFP | PI0† ≥ 0.546 (L17-ONLY), ≤ 0.338 (TWO-SITES), half-width 0.0275 | yes |
| S2 BODY | `PG1[N17←PI0]` ≥ 0.546 | nearly not, given latloc and ERLANGEN X |
| S2 cloze G | Ŵ ≥ 0.104 or ≤ 0.004 | barely; PARTIAL by power |
| S3 labels | δ floor 0.02; interval far narrower | MATCHES-PERM needs 17 shuffled layers to land within 0.02 of a trained model; I found no world for it outside a negligible ΔW |
| S4, charter | ±0.10 | yes, but INDEPENDENT also catches strong effects the null explains |
| S5 | see B5 | MAP-DOES-NOT-PREDICT lands about half the time at best at the room line |

Label gaps: S3 is exhaustive through UNRESOLVED. S1 is exhaustive. S0 is not (F15). S4 has no branch for P-USE. S5's rules overlap, and the order resolves it.

**B6. BLOCKS-FREEZE. §6.3 against §6.1, CLAUDE instruments rules 1–2.** Verdicts do not read their gates.
- S1 reads none of G-ACT10, G-BRANCH.
- S4 reads none of G-USE, G-BRANCH.
- S5 reads none of G-PRE, G-RESTORE, G-SEAL, G-SAMPLE.
- S3 omits G-G0, G-SAMPLE, G-PIN, and sends G-SEAL to DOES-NOT-COUNT while §6.1 says SEAL-BROKEN.
- S2 omits G-SAMPLE, G-READOUT.
- G-STACK sits in §8 with no row or failing input.
- No S5 rule has a ceiling: Δ above D_B* is a defect, not a win.

*Fix:* one first line per stage in §6.3 listing every gate, and a registered test that each failed gate changes the output label. Add `Δ ≤ D_B* + 2·hw`.

**F7. FIX-BEFORE-CODE. §6.1 G-INDEX.** It reads the sealed primary, then removes low layers from band medians: selection on the outcome. The text does not say whether PERM's median drops the same layers. *Fix:* decide it from PG1-against-PERM data or report without exclusion; any excluded layer leaves both terms of d.

**F8. FIX-BEFORE-CODE. §6.1, §6.2.** Room is defined twice: FLOOR + 2δ in G-ROOM-S3, FLOOR + 5δ in §6.2. G-DOSE's strict `>` passes a fall of 0.001. *Fix:* one room rule; each dose step ≥ 2δ.

---

## 3. PERM

**B4. BLOCKS-FREEZE. §2.4, §1.1, §6.3.** The sentences "neuron identity mattered to it" and "took jobs apart" do not follow from d, and nothing makes the label fail.

I tested the obvious argument first and it was wrong. I expected a real gradient write to act near its training inputs, so that a shuffle changes text tokens more and ABOVE-PERM is guaranteed. The arithmetic (A1) gave the reverse: at equal Frobenius norm the real down write is never smaller on read tokens. So **I do not claim ABOVE-PERM is guaranteed.** The terms below push in both directions, and none of them is about jobs.

| consideration | what happens | direction on d |
|---|---|---|
| Rows of up and gate share V | Kept exactly. So at one layer a shuffle barely shows: median r real minus shuffled −0.018 to 0.000 at rel 0.20 and 0.45 (A2), inside δ | near 0 |
| Down columns, realized size | Equal mass is not equal write on the read tokens. Real/shuffled output ratio 0.99, 2.06, 3.05, 4.05, 4.56, 5.09 at domain overlap 0, 0.25, 0.5, 0.75, 0.9, 1.0 (A1) | negative, by an unknown overlap |
| Gate and up of one neuron | Coupling of Δg and Δu is kept; coupling of the write to the neuron's own g, u, d is cut, as intended. Neuron-side in-span share of ΔW₂ at L0–16 is 0.141, 0.144, 0.140 (gate, up, down medians) against chance 0.125, so the structure cut is not visible as alignment to W | unknown |
| L0–16 applied jointly | r at ℓ mixes the write at ℓ with ℓ upstream shuffled layers | positive, grows with depth |
| PI0's attention and norms kept | They were fitted beside the real MLP write and now read a stream they never saw | positive |
| Is PERM a working model? | Unknown. §8 leaves its text read unfrozen. An unstructured write of equal mass is far from text: ppl 1.84e20 (46.7 nats) against π0's 1.75e13 (30.5 nats), on a different host | positive, size unknown |
| H-MAGNITUDE | Bins hold ‖w‖ and e, not ‖ΔW(n)‖, so a neuron receives another neuron's mass. PERM is not "magnitude only" at neuron grain | undefined |

Consequences:
- d is a multi-layer quantity. The one-layer term is near zero, and a large d comes from the terms that have nothing to do with which neuron got which part of the write.
- G-PLANT tests index handling. No gate tests whether PERM can separate a world where jobs were spared from one where they were destroyed.
- Rule 8, realized effects, is not met.

*Fix, replacing PERM's verdict role:*
1. **Own-layer read, by matrix product in the lockstep.** At each ℓ, on PG1's MLP input h: a_PG1 = PG1's g, u; a_own = π0's g, u on the same h; a_perm = (g + πΔg, u + πΔu) on the same h. On π0's input: a_up = PG1's g, u. Report r(a_PG1, a_own) and r(a_PG1, a_up). This needs no extra forward, allows any number of seeds, and has no attention mismatch and no compounding. It removes the §8 row "upstream drift confounded", at the cost of the "not in this run" line in §3. Drops PERM₁ and PERM₂: 3 forwards, not 5.
2. **Realized-size gate.** On calibration tokens, per layer, ‖stream(arm) − stream(PG1)‖ for PERM and PI0. A joint PERM read counts only if the ratio is in [0.8, 1.25].
3. **Bin on ‖ΔW(n)‖ too** (5 × 5 × 5).
4. **Real-write comparator.** The same own-layer read on hop 1, the only real gradient write with measured partial text loss. This is already in the lockstep.
5. **Registered failing input.** On a CPU instance, not the laptop: a small residual stack fine-tuned twice, once with a term keeping task A, once without until A reaches floor. The S3 label must differ. If it does not, S3 stays descriptive.
6. **Optional:** PG1 − ΔW₂, which keeps assignment, mass and both singular bases, so it holds first-order retention fixed and isolates trained direction. One forward at 3M tokens.

Then S3 reports a decomposition with nulls and carries no "identity mattered" label. The claim about jobs comes from S2 and S5, by intervention.

---

## 4. The retention statistic

**F9. FIX-BEFORE-CODE. §0.3.** Rectifying at the mean gives one pole a point mass. For a = act(g)·u most tokens sit near 0 with the gate closed. If μ > 0, closed tokens all give x⁻ ≈ μ, so x⁻ behaves as an open-or-closed indicator. If μ < 0 the point mass moves to x⁺. When sign(μ) differs between models, the point mass changes side and r falls with no change of job. *Fix:* center each model at its per-neuron median, and report the share of poles with a flipped mean sign. Add r_win, r_pole after subtracting each window's mean, because shared topic and position are not removed by r_tok. It costs one mean per batch.

**F10. FIX-BEFORE-CODE. §4.** Mean document length is 1,539 tokens (53.5M / 34,789), under the 2,048 window, so most windows hold two or more documents. `docs.jsonl.gz` has key `i` and no `doc_id`. So fold of a window is undefined, "balanced over folds" has no procedure, and fold B tokens see fold A context. *Fix:* folds by `i`; each window takes its first document's fold, or cut windows at `doc_offsets`.

**F11. FIX-BEFORE-CODE. §2.4.** The median summary and its pole set.
- A band can lose 49 % of its poles with no change in M. High-energy poles count the same as near-silent ones.
- "Non-dead in that pair" makes d compare medians over different pole sets.

*Fix:* use the intersection of non-dead poles across every term. Report the 10th, 50th and 90th percentiles, the energy-weighted mean, and the share of poles below their own null's 5th percentile. Use median of paired differences beside difference of medians.

**F12. FIX-BEFORE-CODE. §8, X5.** Text in a causal shell is a domain π0 never ran. X5 changes the mask on 48-token text but never touches image tokens. *Fix:* bank a for PG1 and PI0 weights in π0's prefix shell on the 100 discovery frames (about 82,000 tokens, minutes) and read r there. This also bounds the domain-overlap term of B4.

**N1. NOTE. §7.** The jackknife is valid here. The deleted unit is a text fold, not a pole, and with 590k poles M is effectively a smooth function of the fold sums, so the classical median failure does not apply. Poles are a census, so no pole sampling is needed. But hash folds from one corpus vary little, the interval will sit far below δ, and it says nothing about corpus choice. *Fix:* 1M wikitext tokens as a second-corpus read.

**N2. NOTE. §2.4.**
- The dead rule catches zero variance only. Add a minimum active-token count before a pole enters S5 or a tail share.
- Layer 0 is the least informative layer of B1, because r there is close to token identity. r_tok handles the label, but report L0 apart.
- `r_clip` at the 99.9th percentile leaves the top 0.1 % of tokens to set r, and it does not detect one-document poles. The spec cites 66 % from one document.

---

## 5. The L17 reasoning

**N17 is correct.** In `compute_layer_complete` the prefix q, o, `post_attention_layernorm` and MLP write only to `outputs_embeds[0]`. After L17 that goes through the final norm to `prefix_output`, and `(_, suffix_out)` discards it. `input_layernorm`, k and v reach the suffix through the concatenated attention. `sample_actions` keeps only `past_key_values`. Two limits: the cached branch runs lerobot's PiGemma decoder, not in the file I read, and S1 tests it exactly. The source file was downloaded without a pin to commit `3f2179f3` (F27).

**B1. BLOCKS-FREEZE. §6.3 S0, §2.1.** `exists X` runs over every checkpoint in J0a, including π0's own descendants: U1 film steps 1 and 5632, `pi0_libero_base`, `pi0_libero_finetuned_v044`. If the public graph holds, the prior, N17 in U1 equals π0's exactly, because torch optimizers skip a parameter with no gradient. So the script returns PARENT-FOUND(U1), and P-PARENT-FOUND makes U1 hop 2's host. The bf16 v044 file reads about 1e-3 and would give PARENT-NEAR. *Fix:* X ranges over non-descendants only: `mix-*`, `pt-*`, `ft-*`, `pi0_fast_base`, `paligemma_binning_droid_jointpos`, π0.5. Descendants enter `graph_ok` only. State W_step0: π0 for U1, pt-224 for U3.

**F13. FIX-BEFORE-CODE. §6.3 `port_ok`.** rel ≤ 1e-5 sits under the bf16 floor of about 1e-3 (`e0a → bf16_floor_note`). openpi's converter defaults to `precision = bfloat16` (`convert_jax_model_to_pytorch.py:562`). JAX parameters are created fp32 and cast at use (`lora.py:44, 57`). The lerobot file is fp32 on disk, and its route is unknown. If it passed through bf16, every key misses, the label is PORT-DIFFERS, and §1.1 writes "wrong weights. Stop." A rounding is not wrong weights. *Fix:* add PORT-ROUNDING: equal after a bf16 cast of both sides, carried as a label, no stop. Report whether π0's values are bf16-representable. Apply the same to PARENT-FOUND.

**F14. FIX-BEFORE-CODE. §0, §9.1.** S0 before the freeze is legitimate: it fixes objects, and the design depends on it. Three conditions are unmet.
- `studies/neuronlineage/` is untracked, so S0's rule and §11.1's priors exist in no commit. *Fix:* tag `neuronlineage-s0-v1` before J0a.
- "S0 reads no contrast data" is false for L15–16: median per-neuron cos against a permuted null is a weight-level preview of S3 in B3. *Fix:* restrict the per-neuron read to L17; C0 reads L15–16 later.
- J0a and J0b run before any offline gate. *Fix:* a small dry-run for those two jobs with the identity pair and planted change.

**F15. FIX-BEFORE-CODE. §6.3 S0, §1.1.**
- The labels are not exhaustive. PORT-UNCHECKED, UNREADABLE and NO-PUBLIC-PARENT-AMONG-READ are in P-S0, not the script.
- PARENT-NEAR, NO-PUBLIC-PARENT and GRAPH-FALSE-IN-LEROBOT have no row, so the executor has no action.
- `graph_ok` false has two causes: N17 moved, or the LM did not move at all because the unit trained expert only. I confirmed `train_expert_only` false for U1 (`u1cfg.json`). For U3 I found no record.

*Fix:* add NO-MOTION when L16 rel ≤ 1e-3. Add one row per label, with the default "continue with pt-224 as parent; carry the label".

F1 answers the 46-arm question: run the pair as a separate first job.

---

## 6. S4 and S5

**B5. BLOCKS-FREEZE. §2.6, §6.3 S5.** S5 is the only held-out intervention, and its null has no room at its line.
- The author's prior is NO-ROOM-S5, so the study's one predictive test may not run.
- The half-width in §2.6 is low. The bank gives 0.0275 at discordance 0.51. Expected 0.020–0.024 at 0.2–0.3.
- MAP-DOES-NOT-PREDICT needs Δ.hi < 0.5·D_B*/3. For a true Δ = 0:

| half-width | D_B* = 0.12 | 0.16 | 0.20 | 0.30 |
|---|---|---|---|---|
| 0.020 | 0.48 does-not-predict, 0.50 other | 0.72 | 0.88 | 0.97 |
| 0.025 | 0.32, 0.65 | 0.53 | 0.72 | 0.95 |
| 0.030 | 0.23, 0.74 | 0.39 | 0.56 | 0.88 |

- The line assumes additive thirds, which §8 doubts. D_b is also the maximum over three bands on RFP-A, so it regresses on RFP-B.

*Fix:* a continuous primary. Paired NLL on sealed wikitext-2 validation tokens, window bootstrap, absolute nats. Banked room: π0's MLP in PG1 at L0–5 and L6–11 adds 1.34 and 1.41 nats (ERLANGEN X, n = 32), and those are the same band definitions. It is also UNITE's readout, so the baseline contrast becomes like for like. Keep RFP-B as secondary. Set the equivalence line from S2's band effect in nats, and verify room by the same calculation before freezing.

**F16. FIX-BEFORE-CODE. §2.5 U.** U is well defined on the joint branch: the prefix mask blocks the suffix, so a(x) does not depend on t, and the gradient covers every path through k and v. Several inputs are unset: x_t (noise draw, or dataset action?), the seed of u_j, and whether position 0 is excluded (§0.3 says every read; here position 0 is an image token). L17's `retain_grad` gives `.grad` None, so "exact 0" passes if code maps None to 0. *Fix:* state x_t = t·z + (1−t)·action with fixed z per frame, in the `NOISE_AT_ONE` convention; state seeds; assert `.grad is None` at L17.

**F17. FIX-BEFORE-CODE. §2.5, G-USE.** Spearman over 300 top-U and 300 random neurons cannot fail on the design. Two separated groups with zero relation inside each give 0.75. The registered input (shuffled ids) does not test this. *Fix:* require within-group Spearman ≥ 0.5 per layer, in the random group.

**F18. FIX-BEFORE-CODE. §2.5, §2.6.** U is validated for a mean clamp, and J5c uses a weight restore. Per-neuron squares do not add over a set. *Fix:* define U_restore = Σ_x (a_restore(x) − a(x))·grad_j(x), from the same gradients, with a_restore by matrix product. For a set, sum the signed terms before squaring.

**F19. FIX-BEFORE-CODE. §2.5 ρ_use.**
- m₂ is a mediator. If use lowers retention through ΔW, conditioning on m₂ reads UNRELATED.
- U scales with ‖d(n)‖² and robot variance. The partial covers change, not level.
- U is mostly read on 768 image tokens, r_n on text tokens only.
- One dataset means one prompt, so "use" is one sentence.
- "Null: bin permutation" names no bins for four covariates.

*Fix:* report ρ with and without m₂. Use Ũ = U/(‖d(n)‖²·e_robot). Add a minimum text-reliability filter. Name the bins. Add a second ALOHA task.

**F20. FIX-BEFORE-CODE. §2.6.** The map does not match the intervention, and the baseline cannot catch a weight-only explanation.
- r_n(PG1, PI0) mixes own write and upstream drift, while `PG1[S←PI0]` writes own weights on PG1's stream. A neuron low through upstream drift has no reason to hurt here.
- Nothing audits the realized effect (rule 8).

*Fix:* the map is r_own from B4. Add COSLOW and COSHIGH by cos(w_PG1(n), w_PI0(n)), a CPU map. If it matches Δ, retention adds nothing. Read r in the LOW and HIGH arms on 200k tokens. The write direction into PG1 is the right primary for power; keep it.

**F21. FIX-BEFORE-CODE. §2.6 sets.** m₂ is heavy-tailed, so inside the top decile low r_n still means high m₂, and summed mass within 5 % hides unequal distributions. Off-diagonal bins hold few neurons, so thirds round to zero. "Trim the largest bins" has no rule, and it breaks equal count. e is variance, not firing rate. *Fix:* pair LOW and HIGH neurons by nearest (m₂, e, activation rate) inside a layer. Match on realized write size, the RMS of the neuron's output change on calibration tokens. Drop unpaired neurons, count them.

**F22. FIX-BEFORE-CODE. §6.3 WIN-OVER-MASS.** Δ is at equal mass and Δ_mass is at unequal mass by construction, so the two are different estimands. Δ > 0 at equal mass already says the map adds to mass. *Fix:* for a head-to-head, use unbinned thirds of each map at equal count.

**F23. FIX-BEFORE-CODE. §1.1 action row, §2.6.** The action row has no rule in §6.3, and it has little room. `act10` RMS is about 0.7 per dimension and `v_rms` 1.0155, so D_noise is near 1 at independent draws, and any partial restore reads "inside the noise". *Fix:* a frozen rule against D(B*) and a matched random set, plus error against dataset actions when G-FIT-ACT passes. Otherwise the row is descriptive.

**F24. FIX-BEFORE-CODE. §2.4 charter.** Disjoint folds remove shared sampling noise, not a shared neuron property. Token-locked neurons hold r on both hops, so COMPOUND can fire from that alone. *Fix:* compute fragility f(n) = r_n(PG1, PG1 + ε·g) from J3d and add it to the partial. Do the same for S4.

---

## 7. Confounds not in §8, and literature pitfalls

**N3. NOTE. Add to §8.**
- A neuron whose sign flips keeps its job mirrored and reads as lost at same-sign poles. Report the negative tail of r_n.
- Bare-shell text is not PG1's own forward either. Its text job is read at reduced fit, so read job claims against GEMMA.
- Pole here means centered; `TopK`, E1 and S6 poles use raw a, so S3's samples and S6 show a different object from r_pole.
- RFP's fixed 5-shot prefix is shared by all items, so an arm-level effect is not sampled by an item bootstrap.
- m₂ adds input-side and output-side weights in different units. `unite_swap.neuron_mass` keeps them apart.
- PERM's and DOSE's anchor: 24.48 and 1.84e20 are gemma-2b plus Gaussian on every 2-D matrix, not `PG1 + ε·g`.

**N4. NOTE. Literature §6 against the spec.** Adopted: L17 first, L17 stratum, per-neuron centering, Pearson, no selection overlap as primary, non-monotone reading in S6. Not adopted:
- Split gate, up, down in C0. w(n) concatenates them.
- "C0's null matches activation rate" (§1.4) is not what §2.4 does: e is variance on text, while the confound is activity during training. Add e_robot for hop 2.
- Null matched on mean and sparsity: bins hold neither.
- Document concentration per pole: no statistic exists.
- Rotated baseline stays exploratory.
- Sibling controls (`mix-*`, π0-FAST) are used for distance only.

---

## 8. RELEARN forecast

**F25. FIX-BEFORE-CODE. §11.2.**
- *Held out?* Not as written. RELEARN reads D at every rung, so "before RELEARN's unblind" leaves LAST3 and AFFINE visible on D. RELEARN is unfrozen, so S2 can change its arms before it freezes. *Fix:* commit before J1a of RELEARN, and restate on `relearn-freeze-v1.0` with any change since `bb0a67b5c` listed.
- *Scorable?* RELEARN step 2 is DNC unless step 1 is RECOVERABLE. The table has no row for that. *Fix:* "unscored if step 1 ≠ RECOVERABLE".
- *Rows overlap.* "L17-ONLY | any" and "BODY | any" meet "any | NO-ROOM or UNRESOLVED". S3 DOES-NOT-COUNT is in no row. *Fix:* precedence, plus a does-not-count row.
- *Wrong readout.* RELEARN scores cloze and the table keys on RFP. *Fix:* key on the cloze-scoped label of B3.

**N5. NOTE. §11.2 mapping.** L17-ONLY is sufficiency of restored PG1 weights. LAST3 is rank-256 LoRA trained on general text. A restore says nothing of learnability in 16M tokens. The row is a directional guess, and should be labelled so. "MIXED or LAST-LAYERS" covers two of four outcomes. If B4 stands, the S3 column adds little.

**Seal.** Nothing in the design reads F. Two guards are needed (F27): pass `item_filter` to `mmlu_cloze`, and mask PCR's bank to G before G-PRE's aggregate.

---

## 9. Executor readiness

**F26. FIX-BEFORE-CODE. Unsettled choices.**
- Off-diagonal pairs behind G-INDEX: how many, how matched.
- Whether τ is subtracted before or after rectification.
- Whether r_clip clips a then rectifies, per sign or not.
- DOSE: which tensors, and do L0–16 attention tensors get it?
- Bins for ρ_job's and ρ_use's nulls.
- What X's G-PRE is checked against: P-PARENT-FOUND has no known number.
- Head rows on RFP.
- Action transform for G-FIT-ACT: it needs `_encode_actions_inv`, the delta mask of openpi's ALOHA config, and a horizon at 50 fps. §4 specifies only the input transform.
- §7 says nothing else is confirmatory, then gives S4 a confirmatory sign.

**F27. FIX-BEFORE-CODE. §9.2, §9.5: REUSED records that are not true.**
- `mmlu_cloze` has no head-row restriction; RELEARN books that as NEW. `passage_cloze` has none either.
- `n5a_pi0_libero_eval._install` pip-installs unpinned lerobot `main`, plus LIBERO packages. §9.5 says commit `3f2179f3`. An unpinned install can change `modeling_pi0.py` under G-ACT10.
- `item_filter` exists but must be passed and asserted.

*Fix:* mark these NEW; add a pinned install.

**F28. FIX-BEFORE-CODE. §6.4, §12 memory and throughput.** P-THROUGHPUT fires by construction: 10M tokens in 5.5 h is 505 tok/s, against a 2,000 tok/s trigger. Memory: 25 GB decoders, 12–24 GB τ, 7 GB moments, so 44–56 GB against the L40S's 48 GB, and batch 8 → 4 shrinks none of it. *Fix:* set the trigger from the budget's rate. Keep τ and moments in CPU RAM. F2's 3-model design removes most of this.

**N6. NOTE. Budget.** The total is plausible under the 30 GPU-h ceiling. S2 is likely low. 15,616 candidate forwards per arm at 25/s is 10.4 min, or 8 GPU-h over 46 arms, if a "prompt" is one candidate. I did not confirm that unit. The `G-EAGER` "slow cost row" does not exist in §12.

**N7. NOTE. Sessions.** The skill sets about two new instruments or ten arms per session. S-A writes six NEW modules and S-B holds 46 arms.

**N8. NOTE. G-ACT10.** RMS within 1 % is a weak check of a deterministic read. `GF.probe_noise` appears to regenerate the noises, so compare element-wise, or state why not. G-PRE has no PG1 RFP anchor; MENDELEEV's 0.6325, PaliGemma wrapper, is the nearest.

**N9. NOTE. Line drift.** `unite_swap.restore_neurons` is at line 145, not 56. §9.2 already says to re-verify.

---

## Appendix A. Checks, reproducible

**A0. Room.** LACUNA banks, F masked by `int(h,16) % 2 == 1`, G by `(v>>1) % 7 < 2`, 2,000 draws, seed 1337. G: gemma-2b 0.4275, PG1 0.3519, π0 0.2437, g 0.1082 [0.0782, 0.1355]. RFP: 0.995, 0.634, 0.250, g 0.384 [0.356, 0.411], discordant 0.511. In-span shares: `e2_geometry.json → per_tensor[].form_ft2.f_perp`, 1 − f_perp.

**A1. Down side.** N = 4,096 neurons, a = act(g·h)·(u·h), h on 64 dimensions. Real write D = Gᵀ A_r over 2,048 robot-domain tokens, unit Frobenius norm. Read tokens mix the robot subspace at cosine ρ. Output RMS on read tokens:

| ρ | real | shuffled, 5 seeds |
|---|---|---|
| 0.00 | 0.0859 | 0.0869 ± 0.0025 |
| 0.25 | 0.1776 | 0.0862 ± 0.0025 |
| 0.50 | 0.2643 | 0.0867 ± 0.0021 |
| 0.75 | 0.3490 | 0.0861 ± 0.0031 |
| 0.90 | 0.3946 | 0.0866 ± 0.0029 |
| 1.00 | 0.4310 | 0.0848 ± 0.0015 |

**A2. Row side, one layer.** Δu = (act(g_r)·s)ᵀ H_r, Δg = (act′(g_r)·u_r·s)ᵀ H_r, s a low-rank signal, scaled to rel. Median Pearson on read tokens:

| rel | ρ | real | shuffled, 3 seeds | d |
|---|---|---|---|---|
| 0.20 | 0.5 | 0.9352 | 0.9411 | −0.0059 |
| 0.20 | 1.0 | 0.8726 | 0.8906 | −0.0180 |
| 0.45 | 0.5 | 0.7549 | 0.7637 | −0.0089 |
| 0.45 | 1.0 | 0.6273 | 0.6312 | −0.0039 |

At ρ = 0 both read 1.000, because the rows lie outside the read subspace; that row carries no information. A1 and A2 are arithmetic on synthetic tensors, with no training and no π0 weight. They show what a term can do, not its size in π0.

```python
# A1 core (numpy). A2 replaces Dd with Du, Dg above and reads Pearson of a before and after.
def act(g): return 0.5*g*(1+np.tanh(np.sqrt(2/np.pi)*(g+0.044715*g**3)))
Q,_ = np.linalg.qr(rng.standard_normal((k,k))); Sr, Sn = Q[:,:16], Q[:,16:32]
acts = lambda h: (lambda a: a-a.mean(0,keepdims=True))(act(h@G.T)*(h@U.T))
Hr = rng.standard_normal((Tr,16))@Sr.T*np.sqrt(k/16); Ar = acts(Hr)
Gr = rng.standard_normal((Tr,4))@rng.standard_normal((4,c))
Dd = Gr.T@Ar; Dd /= np.linalg.norm(Dd)
S = np.sqrt(rho)*Sr+np.sqrt(1-rho)*Sn; At = acts(rng.standard_normal((Tt,16))@S.T*np.sqrt(k/16))
real = np.sqrt(((At@Dd.T)**2).mean()); shuf = np.sqrt(((At@Dd[:,rng.permutation(N)].T)**2).mean())
# seed 1337, N=4096, c=64, k=64, Tr=2048, Tt=8192; G, U ~ N(0, 1/k) (A2: N(0, 4/k))
```
