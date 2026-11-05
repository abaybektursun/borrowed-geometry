# NEURONLINEAGE — pre-registration (DRAFT v1.2, not frozen)

Every π0 text score in this repo passes through backbone layer 17, and public code says most of layer 17 cannot
change an action. So nobody has measured whether layers 0–16 lost their text jobs. This study first restores the
action-silent part of layer 17 and reads text. If text does not come back, it measures per pole on gemma-2b →
PaliGemma-1 → π0, with activations that do not pass through layer 17, and tests that map on held-out text.

## 0. Status and provenance

| field | value |
|---|---|
| status | **DRAFT v1.2**, 2026-11-04. Nothing has run. Order: tag `neuronlineage-s0-v1` (this file) → S0 weights → branch fills §0.3 → all code, `pytest`, offline dry-run with samples → the user tags `neuronlineage-freeze-v1.0` (SHA and UTC written here). Later changes are dated amendments in §0.4. |
| written | branch `research/neuronlineage`, worktree `../interp_research-neuronlineage`, from `main` at `a36a23e5e`; method `~/.claude/skills/research-spec/SKILL.md` Phase 0–1 and repo `CLAUDE.md` |
| parents | `AUDIT_2026-11-04.md`; `LITERATURE_2026-11-04.md` (38 web queries plus API searches); `review_2026-11-04_critic_v1.md` (6 B, 28 F, 9 N); `review_2026-11-04_verify_v1.md` (68 verified, 39 wrong, 4 unverifiable); `review_2026-11-04_critic_v1_1.md` (61 of 73 closed, 12 partly; 2 B, 18 F, 15 N, applied in v1.2) |
| charter | `studies/lineage/paligemma1-pi0/README.md`: "does the second rewrite compound on the first, or overwrite it?" |
| the user's idea | 2026-11-04: the clean-neuron work gives a new perspective on this lineage. No source uses the name "Renaissance" for this work (literature §4); we read it as the wave after Goodfire's essay. |
| live files (executor) | `JOURNAL.md` (from the first launch), `HANDOFF.md`, `GRID.md` (§11), `CLAIMS.md` (IDs L1…), `results/`, `figures/`, `RESULT.md` (after the critic) |

### 0.1 Changes, and corrections to the record

| # | change | source |
|---|---|---|
| C1 | N17 pair is its own first job, J2a. Curves shrink to 9 descriptive arms, J2b | critic F1, F3 |
| C2 | The run ends at `L17-ONLY(READING+RECALL)`. S3–S5 are then a new user decision | critic F2 |
| C3 | PERM no longer carries a verdict. S3 is a descriptive table, read by matrix product: own write and upstream drift are separated at no extra forward. No "identity mattered" claim comes from S3. Jobs are claimed only by intervention (S2, S4) | critic B4, F20 |
| C4 | Lockstep is 3 models, 3M tokens, MLP inputs held instead of activations | critic F2, verifier C06 |
| C5 | S4's primary is paired NLL in nats on sealed wikitext-2 validation; its room is measured on control pairs | critic B5, verifier A28 |
| C6 | S2 rule rewritten: mean-fixed N17 arms, whole-L17 arms, structured controls for the fall, cloze scope, ceilings | critic B2, B3, F5, F6 |
| C7 | S0: candidates exclude π0's descendants; rounding label; NO-MOTION; a row for every label | critic B1, F13–F15, verifier C17, C18 |
| C8 | Every verdict's first line reads its gates; each failed gate has a test that it changes the label | critic B6, verifier D07 |
| C9 | Pole is the repo's: sign of raw a. Pearson centers inside. No rectification at a mean | critic F9, N3 |
| C10 | Sets pair LOW and HIGH neurons by nearest covariates; weight-cosine baseline added; head-to-head at equal count | critic F20–F22 |
| C11 | Actions (S5) run only after `MAP-PREDICTS`. Use is a first-order restore, not a mean clamp. Validity is within group | critic F4, F17, F18, F23 |
| C12 | Shared drivers (v1's S6) moved to a successor: no verdict read it and nothing in this run depends on it | critic F3 |
| C13 | RELEARN forecast keyed on cloze scope, commits before RELEARN's J1a, unscored if its step 1 is not RECOVERABLE | critic F25 |
| C14 | Every read over the full head, as every bank was. Scores carry the shell they were measured in | verifier B07, shell table |
| C15 | Numbers, paths, lines, pins and counts corrected | verifier, all WRONG items |
| C16 | v1.2: S4 sets are thirds of r_own residualized on pre-write covariates. Realized write size is a mediator, not a covariate: job change acts on text through it, so holding it fixed removes the effect under test. It is reported, not matched. E comes from RAND arms on WV | critic 2 NF1; author on the mediator |
| C17 | v1.2: fragility f has no ΔW in it; rank nulls use 25 bins without ‖ΔW₂‖ | critic 2 NF2 |
| C18 | v1.2: S0 chain order, NO-MOTION line, pins, sign of ⁺ in a PG1 host, cloze scope on `L17-WHOLE`, G-RANGE-CLOZE, fold order by hash, G-DOSE, active token, gates harmonized, S5 text clause against RAND, all code before the freeze tag | critic 2 NF3–NF20 |

Corrections to the record:
1. `2026-05-31_pi_trajectory_journal.md:32-33, 149`, `e1_5_port.py:73` and `2026-06-01_e2b_reuse_result.md:140, 153` call L17 "the readout layer whose residual the action expert consumes". Public code discards that output (audit §8.1). Retag when S0 and S1 are read.
2. "Public graph plus pt-224 parent" is false for this checkpoint as a joint statement: L17 no-path tensors moved (audit §2.7 row a). My earlier note that L17 MLP weights "must be unchanged" was wrong.
3. The audit's scale line said 295,872 neurons; 18 × 16,384 = 294,912 (589,824 poles). Corrected in `AUDIT_2026-11-04.md`.

### 0.2 Already-done audit — prior measurements on these cells

Full table with keys: `AUDIT_2026-11-04.md` §1. Bucket `B` = `s3://pg-lineage-769063704696`. Shell: **base** = gemma-2b embed and head; **own** = the object's own tied embed and head; **VLM** = PaliGemma wrapper, blank image.

| measurement | result | shell | artifact |
|---|---|---|---|
| MMLU cloze, n = 14,042 | gemma-2b 41.62, PG1 33.80, π0 24.28 | native, base, own | `B/results/lacuna_text_{a,c}/out/lacuna_text_banks.json → <row>.cloze.acc_pct` |
| same, on G (1,904, recomputed by the critic) | gemma-2b 0.4275, PG1 0.3519, π0 0.2437; gap 0.108 [0.078, 0.136] | same | same, `per_item` |
| RFP cloze, n = 2,000 | gemma-2b 0.995, PG1 0.634, π0 0.250 | native, base, own | same → `<row>.rfp_cloze` |
| RFP, other shells | PG1 0.6325, π0 0.247 (VLM); π0 0.251 (own), π0 0.2435 (base); FLOOR 0.269; gap half-width at n = 2,000: 0.026 | VLM, own, base | `B/results/mdl/S3/1b-pi0_beh_1b-pi0_graft/rs1/out/1b-pi0_beh/per_item/`; `B/results/rfp_control/out/read_from_passage_control.json → meta` |
| wikitext ppl, 119,999 tokens | gemma-2b 13.70, PG1 412.71, π0 1.75e13 | native, base, own | `lacuna_text_{a,c} → <row>.ppl.ppl` |
| PG1 + Gaussian matched to ‖ΔW₂‖ (total 527.16) | cloze 24.40, RFP 0.270, ppl 1.84e20 | base | `B/results/lacuna_text_b/out/lacuna_text_banks.json → matched_dw` |
| PCR cloze | gemma-2b 41.80, FLOOR 24.60, π0 24.16 | native, base, own | `B/results/pcr_full/out/policy_content_readout.json → meta.*.cloze_acc_pct` |
| Depth bands, wikitext NLL, n = 32 | π0 host with PG1 MLP L12–17: 31.81 → 9.31 nats. PG1 host with π0 MLP L12–17: 3.58 → 30.39. π0 MLP L0–5 or L6–11 into PG1: 4.92, 4.99. No band resolves L17 alone | VLM | `B/results/erlangen_x2/out/erlangen_x.json → cells` |
| Single restores, VQA forced choice, n = 64 | PG1 0.844, π0 0.250; restoring L17's MLP alone 0.266 | VLM | `B/results/erlangen_d3/out/erlangen_d.json → oracle_calls` |
| Activation patch, gemma-2b residual over π0's layer output, MMLU letter, n = 1,543 | ΔRF L16 0.005 [0.000, 0.015]; L17 0.954 | swap-back | `B/results/latloc_arm3/out/latloc_arm3.json → delta_rf_profile` |
| Crosscoder features at L9, L14 | LOST 0.0217, 0.0745; retention 93–98 %, from prose | — | `studies/lineage/paligemma1-pi0/research/2026-08-03_tessera_fix_result.md:251-252` |
| Per-matrix ΔW₁, ΔW₂ | audit §2.1; L17 carries 0.19 of ‖ΔW₂‖²; its MLP change is low-rank and coherent | — | `B/results/e2_lm_geometry/out/e2_geometry.json → per_tensor` |
| Weight-sparse forgetting, Ai2 lineage | top 10,000 of 350,208 neurons hold 5.1 % of MLP mass at H5; no top-k win; tail sets not count-matched | — | `studies/unite/results/RESULTS.md` |
| π0 action read | one bank, GESTALT shim on LIBERO frames, no stats; a known number, not an honest observation set | — | `B/results/gestalt_field/out/bank_pi0.npz → act10` |

**Not found in any artifact:** per-neuron ΔW on these checkpoints; a per-neuron activation read on gemma-2b, PG1 or π0; a depth scan on cloze or RFP (`1b-pi0_graft` never ran: `pipeline_status.json → steps[0].returncode` 1); a check of `lerobot/pi0_base` against the JAX checkpoint; a π0 action read on honest observations.

### 0.3 Objects, defined once

- **GEMMA.** `google/gemma-2b` at `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`, as is.
- **PG1.** OWN-EMBED shell (RELEARN §0.3, `_build_ownembed_model`, `ownembed_retention.py:55`) with `embed_tokens`, decoder and final norm of `google/paligemma-3b-pt-224` at `35e4f46485b4d07967e7e9935bc3786aad50687c`. §1.1 and §6.4 P-PARENT-FOUND say when another checkpoint takes its hop-2 slot.
- **PI0.** OWN-EMBED shell with π0's `paligemma.lm_head` as tied embedding and head, decoder and final norm via `remap_backbone_lm` (`infra/pg/pi0_port.py:18`), from `lerobot/pi0_base` at `25c379b52ba2ff8788cab921758a3cc3fe3f77f2`, read from `B/parallax/cloud-builder/parallax-pi0-p2-model-s3-stage-v1/files/pi0_base/model.safetensors`, sha256 `8229fd9a…`.
- **PI0-POLICY.** The same file in lerobot's `PI0Policy`, stack §9.5.
- **FLOOR.** RELEARN §0.3: GEMMA with every 2-D decoder matrix redrawn, seed 1337, base embed.
- **U1, U3, U3c.** Our fine-tune films: `B/weights/plenum_film/U1/seed0/<step>/pretrained_model/model.safetensors` (π0 trained on LIBERO, `train_expert_only` false, BF16), same for U3 (PG1 plus fresh expert), `B/weights/lacuna_units/U3c/model.safetensors`.
- **Forward condition.** Bare causal text LM, no image tokens, bf16 weights, fp32 arithmetic on activations and logits, tokenizer `google/gemma-2b` with BOS. Every log-softmax runs over the object's full head, as every bank did. PI0-POLICY runs in its own bidirectional prefix shell, only in S1 and S5.
- **Neuron.** (ℓ, n), ℓ in 0..17, n in 0..16,383. a = act(g)·u with g = gate·h, u = up·h, h the MLP input (`post_attention_layernorm` output). 294,912 neurons. Position 0 is excluded from every text read.
- **Pole.** (ℓ, n, s): the repo's pole. s = + reads x⁺ = max(a, 0); s = − reads x⁻ = max(−a, 0). 589,824 poles.
- **Tensor sets.** **N17**: L17 `q_proj`, `o_proj`, `post_attention_layernorm`, `gate_proj`, `up_proj`, `down_proj`, plus the final norm: no path to an action under public code (`compute_layer_complete`, `modeling_pi0.py`). **P17**: L17 `input_layernorm`, `k_proj`, `v_proj`: the expert reads these. **MLP(a..b)**: gate, up, down of layers a..b. **LAYER(a..b)**: every tensor of layers a..b.
- **Swap notation.** `PI0[x←PG1]` is PI0 with tensors x copied from PG1. **PI0†** = `PI0[N17←PG1]`. Superscript ⁺ moves the stream at the input of L17 toward the parent of the swapped-in tensors, in fp32: +δ₁₇ in a PI0 host, −δ₁₇ in a PG1 host, with δ₁₇ = mean of PG1's stream minus mean of PI0's stream there, per coordinate, on the first 120,000 tokens of `wikitext-2-raw-v1` train.
- **Directions.** *Restore*: PG1 tensors into PI0. *Write*: PI0 tensors into PG1.
- **Short names.** C0: the per-neuron weight comparison of §2.4. E3: the instruments study's result that a clusterer job is partly the marked token (`studies/instruments/results/e3/verdict_e3.json`). Q3: the literature question on how π0 was trained.
- **Active token.** A token where x ≥ 1e-3 of the layer's median pole maximum, from calibration. **Rate** = active count / tokens.
- **Bands.** B1 = L0–5, B2 = L6–11, B3 = L12–16 (ERLANGEN's groups with L17 taken out). L17 is always apart.
- **Items.** D, F, G as in RELEARN §0.3 (`infra/pg/w16_probes.py:210-222`). **F is never read**: `item_filter` passed to every MMLU read and asserted; PCR's bank is masked to D before any aggregate. RFP-A = the first 2,000 items of `build_synth(20260620, 4000)`, the banked set. RFP-B = the next 2,000, new, sealed. WV = all of `wikitext-2-raw-v1` validation at `b08601e…`, windows of BOS + 1023, sealed for S4.

### 0.4 Amendments — none yet.

## 1. Question, hypotheses, refutation table

### 1.1 What each outcome decides

| outcome | what is done next |
|---|---|
| S0, S2 `DOES-NOT-COUNT` | Fix once on a fresh prefix, rerun, then STOPPED(gate). No later stage runs on a rejected shell |
| S0 `PORT-DIFFERS` | Every π0 text number in the repo was measured on other weights. Stop; build PI0 from JAX; re-read the anchors as new numbers; resume |
| S0 `PORT-ROUNDING`, `PORT-EQUAL` | Continue; label carried |
| S0 `PORT-UNCHECKED` | Continue; every later label carries it |
| S0 `PARENT-FOUND(C)`, C a Google PaliGemma | C replaces PG1 as hop-2 parent; retag every ΔW₂ number; P-PARENT-FOUND |
| S0 `PARENT-FOUND(C)`, C a PI checkpoint | PG1 stays the text anchor; write that π0's N17 equals that checkpoint's, with no claim of direction; label carried |
| S0 `PARENT-NEAR(C)` | Continue with PG1; add C as an extra host in J2a; label carried |
| S0 `NO-PUBLIC-PARENT` or `-AMONG-READ` | Continue with PG1. N17 holds a write of unknown origin |
| S0 `GRAPH-HOLDS`, `GRAPH-FALSE`, `NO-MOTION` | `GRAPH-HOLDS`: public graph holds under lerobot training. `GRAPH-FALSE`: go to S1, which decides. `NO-MOTION`: not tested; S1 decides |
| S0 L17 `INDEX-LOST` | L17 poles have no lineage; L17 stays out of every neuron table |
| S1 `ACTION-SILENT` | N17 writes are exactly zero action change |
| S1 `ACTION-CHANGES` | Public graph is not the deployed graph. STOPPED(S1); the differing elements are reported |
| S1 `DOES-NOT-COUNT` | The L16 write did not move actions: harness defect. Fix, rerun once, then STOPPED |
| S2 `L17-ONLY(READING+RECALL)` | Write: "in the bare text shell, π0's text floor is held by tensors that cannot change its actions"; report PI0†'s absolute scores; retag the lineage claim that π0 lost text capability. **The run ends here.** S3–S5 are a new decision for the user |
| S2 `L17-ONLY(READING)` | Write the same sentence for reading from context only. Continue |
| S2 `L17-WHOLE(READING+RECALL)` or `(READING)` | Write that text returns, in that scope, with all of L17 restored, so the action path P17 is involved. Continue |
| S2 `TWO-SITES` | Write: "N17 alone reaches the floor, and L0–16 also hold it there, by intervention". Continue |
| S2 `BODY`, `NON-ADDITIVE`, `PARTIAL` | Report the arms; no tensor claim. Continue |
| S3 table | Descriptive: the per-pole number nobody has, split into own write and upstream drift, for both hops. Answers the charter by its label |
| S4 `MAP-PREDICTS` | The map picks the neurons whose write costs PG1 text, at equal count, mass and activation. Go to S5 |
| S4 `MAP-DOES-NOT-PREDICT` | Per-pole retention describes; it does not predict intervention at this grain. Stated as such. The run ends |
| S4 `MAP-OPPOSITE` | High-retention neurons cost more. Reported as measured; a successor question. The run ends |
| S4 `NO-ROOM` | π0's MLP writes at L0–16 do not move PG1's NLL by enough to test the map. Reported as that finding. The run ends |
| S4 `UNRESOLVED` or `DOES-NOT-COUNT` | Numbers reported; no sentence. The run ends |
| S5 `TEXT-AT-LOW-ACTION-COST` | Practical result: the map finds neurons whose restore gives text back at below-random action change, with the numbers |
| S5 `NOT-SEPARATED` or `DOES-NOT-COUNT` | The map does not separate action cost, or the read does not count. Reported |

### 1.2 Hypotheses

- **H-ARTIFACT.** The instrument or a confound moves the number. *Refuted by* every gate read by a verdict (§6.3) passing and the controls of §5 firing.
- **H-PORT.** `lerobot/pi0_base` differs from `gs://openpi-assets/checkpoints/pi0_base` beyond rounding. *Refuted by* per-tensor equality.
- **H-OTHER-PARENT.** π0 was initialized from a checkpoint other than pt-224. *Predicts* L17 q, o, up, gate, down equal to that checkpoint. *Refuted by* no match and every distance at least half the distance to pt-224.
- **H-PREFIX-WRITE.** A term on the prefix output, absent from public code, moved N17. It is what remains when the two above fail. *Refuted by* `PARENT-FOUND(C)` with C a Google PaliGemma. No public file can confirm it.
- **H-GRAPH.** A write to N17 changes no action. *Refuted by* one differing element.
- **H-L17.** N17 holds π0's text loss. *Predicts* Rise and Fall both at least 0.70 gap. *Refuted by* max(Rise, Rise⁺).hi ≤ 0.30 gap.
- **H-BODY-TOO.** L0–16 hold it as well. *Predicts* no restore at L17 raises text past 0.30 gap, though Fall reaches 0.70 gap. *Refuted by* any such restore reaching 0.70 gap.
- **H-MAP** vs **H-NO-MAP.** At equal count, mass and activity, writing the neurons whose own write changes their job most into PG1 raises wikitext NLL more than writing those it changes least. *Refuted by* Δ inside ±E.
- **H-COMPOUND** vs **H-INDEPENDENT** (the charter). Net of weight norm, activation and fragility, the neurons that change on hop 1 are the ones that change on hop 2. *Refuted by* ρ inside ±0.10 or inside its binned null.

### 1.3 Refutation table

| pair | separating observation | stage |
|---|---|---|
| H-PORT vs not | per-tensor rel, raw and after bf16 cast | S0 |
| H-OTHER-PARENT vs H-PREFIX-WRITE | rel(π0, C) on L17 against rel(π0, pt-224) | S0 |
| H-GRAPH vs not | `torch.equal` on actions after an N17 write; an L16 write as the failing input | S1 |
| H-L17 vs H-BODY-TOO | Rise, Rise⁺, RiseL, RiseL⁺, Fall on RFP-A against 0.70 and 0.30 gap; cloze on D for scope | S2 |
| H-MAP vs H-NO-MAP | Δ on WV in nats against ±E | S4 |
| H-COMPOUND vs H-INDEPENDENT | ρ_job, ρ_w against ±0.10 and a binned null | S3 |

### 1.4 Literature — what is and is not new

Full record and queries: `LITERATURE_2026-11-04.md`. Closest same-index work: 54.4 % of 256 AlexNet conv5 units keep a concept label through one fine-tune, with no null (1711.05611 §3.7); per-unit Pearson plus sign-split top words through one hop on a biLSTM (2106.04935). On this model family: value vectors, 10 per layer, weights only, possibly π0-FAST (2509.00328); layerwise probes, not units (2606.19297).

What would be a relabel: "neurons keep their jobs while the head fails" is taken at coarse grain (2509.00328, 2606.19297, TESSERA). Retention falling toward the last layers is the published expectation (2007.07400). Fall near gap is expected from latloc Arm 3 and ERLANGEN X, so **Rise is the decisive number**. New here: an N17 restore read at exactly zero action change; per-pole retention split into own write and upstream drift on two hops; a held-out test of that map by intervention.

Pitfalls adopted: scale-free statistics (1511.07543, 2512.01797); no selection overlap as a primary (2605.12290); a high diagonal is expected from shared initialization, so no claim rests on it; neurons that fire more get more gradient on both hops, so C0 conditions on activation (keystone neurons, repo note). Field name for C0 and the charter: node re-use against node activation (2205.09029).

On Q3: paper App. B and public code agree no loss reads `prefix_out`. Public `pi0.py` also lacks the text loss the π0.5 paper states, so public code is weak evidence about an internal run. No source names π0's initialization file.

## 2. The measurements and the exact instruments

### 2.1 S0 — weights only, no forward

Per key and pair: sha256 of fp32 little-endian bytes; ‖A−B‖_F; rel = ‖A−B‖_F/‖A‖_F; cos; c = ⟨A,B⟩/⟨A,A⟩; res = ‖B − cA‖_F/‖A‖_F; the same after casting both sides to bf16. Median per-neuron cos(w_A(n), w_B(n)) at L17 only, w(n) = concat(up[n,:], gate[n,:], down[:,n]), against a within-layer permutation of n. L15–16 are read per tensor, never per neuron: that would preview S3.

- **J0a `neuronlineage_l17hash`** (NEW, CPU, `--no-weights`). Byte-range reads of L15–17 and norms. A key normalizer with a count assert handles four layouts: `model.paligemma_with_expert.paligemma.model.language_model.layers.N` (films, U3c, BF16), π0's, `language_model.model.layers.N` (pt-224), `model.layers.N` (gemma-2b). `remap_backbone_lm` returns `{}` on a film file, so it is not used here.
  - Candidates **C** (not π0's descendants), pinned: `google/paligemma-3b-mix-224` at `d1d8734c9c3ad0ccfeea4afc270faa356c2ba515`, `mix-448` at `ead2d9a35598cb89119af004f5d023b311d1c4a1`, `pt-448` at `b714490ff582c78fb13d35175505831497970a75`, `pt-896` at `f80dd60ed0c372afa26a9668b30d2eb399af2911`, `ft-scicap-224` at `9a1dc1500aadd719dbfcc3943bf5557be1bb2d38`, `ft-cococap-224` at `9fe608b5f2df6db522fab2278b227fefdd57572a`, π0.5 sealed LM.
  - Descendants. Read by the GRAPH rule: U1 step 5632, U3 step 4096. Reported beside it, no rule: U1 step 1, U3 step 512, U3c, `pi0_libero_finetuned_v044`, `lerobot/pi0_libero_base` at `98ac51b805725b9f6cc90ad0b92b8b8ecbefa9eb`.
- **J0b `neuronlineage_jaxport`** (NEW, CPU, `pip install tensorstore` in the job; zarr over the ocdbt driver). Reads `gs://openpi-assets/checkpoints/{pi0_base,pi0_fast_base,paligemma_binning_droid_jointpos,pi05_base}/params`. Mapping from openpi `examples/convert_jax_model_to_pytorch.py`. Compares every backbone LM tensor of `pi0_base` with the lerobot file; adds the other three to C at L15–17.

### 2.2 S1 — the action no-path gate

**J1a `neuronlineage_obs`** banks observations (§4). **J1b `neuronlineage_nopath`** (NEW over lerobot `PI0Policy`): on 64 discovery frames, 4 fixed noises, 10-step Euler, read `sample_actions`: unmodified twice; after copying PG1's N17; after writing zeros into N17; with PG1's MLP(16..16). Before that, the first GPU read reproduces `act10` element-wise on the GESTALT shim (G-ACT10).

### 2.3 S2 — the N17 pair, and bands

**J2a `neuronlineage_n17`** (NEW; REUSED `unite_swap.copy_in`, `clone`). 15 arms. Embedding and head stay the host's.

| arm | role |
|---|---|
| GEMMA, FLOOR, PG1, PI0 | hosts; G-PRE passes here before any other arm is read |
| PI0† ; `PG1[N17←PI0]` | Rise and Fall |
| PI0†⁺ ; `PG1[N17←PI0]⁺` | is the reading an offset |
| `PI0[LAYER(17)+norm←PG1]` and its ⁺ form | RiseL: does P17 hold it |
| `PG1 + π(ΔW₂)` on L17 up, gate, down with π a uniform permutation of n, seed 1337, real q, o, norms; `PG1 + Gaussian` per-matrix matched on N17 | structured controls for Fall: is any last-layer write of this size enough |
| `PG1[MLP(B1)←PI0]`, `PG1[MLP(B2)←PI0]`, `PG1[MLP(B3)←PI0]` | band writes in nats, for S4's room |

Readouts:
- **RFP cloze on RFP-A** (primary for the label), `read_from_passage.passage_cloze`, every arm.
- **MMLU cloze on D**, `text_eval.mmlu_cloze:677`, on PG1, PI0, FLOOR, PI0†, `PG1[N17←PI0]`, `PI0[LAYER(17)+norm←PG1]`. Decides the scope of `L17-ONLY` and `L17-WHOLE`.
- **Wikitext NLL**, BOS, 64 × 512 on test, ERLANGEN's protocol (`erlangen_c6b.py:81-106`, closure copied, NEW), per window, every arm.
- **Letter on G**, hosts and the N17 pair; `' A'` and `'A'` both banked with the actual top token. Room 3.83 points; it decides nothing.
- **Continuations** P1–P3 of RELEARN §2.1, every arm.

Quantities (RFP-A; same names on D): gap = acc(PG1) − acc(PI0). Rise = acc(PI0†) − acc(PI0). Fall = acc(PG1) − acc(`PG1[N17←PI0]`). RiseL = acc(`PI0[LAYER(17)+norm←PG1]`) − acc(PI0). ⁺ forms likewise. Absolute accuracies stand beside every difference.

RFP has room 0.384 but is a read from context: two of four choices are in the passage, so a copy with no binding reads 0.50. MMLU cloze on D has room 0.111 [0.095, 0.127] on the banks (PG1 base-embed; no own-embed bank exists) and half-width 0.016. So RFP labels the depth, and cloze sets what the label may claim.

**J2b `neuronlineage_curves`** (descriptive, no verdict, skipped after `L17-ONLY(READING+RECALL)`). RS(k) = `PI0[LAYER(k..17)+norm←PG1]` and WR(k) = `PG1[LAYER(k..17)+norm←PI0]`, k in {16, 12, 6, 0}; WR(17); RS(12)⁺ with δ₁₂, the same statistic as δ₁₇ at the input of L12 on the same tokens. 10 arms, RFP-A, cloze on G, NLL. This is the depth scan `1b-pi0_graft` never did.

### 2.4 S3 — per-neuron weights and per-pole retention (descriptive)

**J3b `neuronlineage_dw`** (NEW, CPU, fp64). C0 on 54 matrices. For each neuron, gate and up rows and the down column apart: ΔW₁(n) = w_PG1(n) − w_GEMMA(n), ΔW₂(n) = w_PI0(n) − w_PG1(n). m₁ᵢⁿ, m₂ᵢⁿ on up + gate; m₁ᵒᵘᵗ, m₂ᵒᵘᵗ on down (`unite_swap.neuron_mass` keeps them apart); c(n) = cos(ΔW₁(n), ΔW₂(n)). Per band and L17 apart: ρ_wⁱⁿ and ρ_wᵒᵘᵗ = partial Spearman of (m₁, m₂) on each side, given (log‖w_PG1(n)‖, log e, f); median c(n); share of m₂ in the top 3 % of neurons; cos_down(n) = cos(down_PG1[:,n], down_PI0[:,n]). Null: permute n inside the 25 rank bins, 1,000 draws.

**J3c `neuronlineage_lockstep`** (NEW over a pre-hook on `mlp`). GEMMA, PG1, PI0 run forward on the same windows. Each forward only banks h_ℓ, its MLP input, in fp32: 8 × 2048 × 2048 × 4 B per layer, 2.25 GiB per model per batch. Then, layer by layer, every arm is a matrix product on a held h, fold sums update, and the arrays are freed. No activation of 1 GiB per layer is held per model, and every new arm costs no forward. Write Δg = h·(gate_π − gate_PG1), Δu likewise, on PG1's h; a(g, u) = act(g)·u.

| arm | definition | pair read against |
|---|---|---|
| a_G, a_P, a_π | each model's own weights on its own h | (a_G, a_P) hop 1; (a_P, a_π) hop 2; (a_G, a_π) both |
| a_own² | π0's weights on PG1's h | (a_P, a_own²): hop 2, own write only |
| a_up² | PG1's weights on π0's h | (a_P, a_up²): hop 2, upstream only |
| a_own¹, a_up¹ | same for hop 1 | (a_G, a_own¹), (a_G, a_up¹) |
| a_perm(s) | a(g + π_s Δg, u + π_s Δu), s = 1, 2 | (a_P, a_perm): same write, neuron assignment shuffled inside bins |
| a_gauss(ε) | one Gaussian draw, rows scaled to each neuron's ε‖Δgate(n)‖, ε‖Δup(n)‖, ε in 0.25, 0.5, 1 | (a_P, a_gauss): same row size, random direction; ‖Δa_gauss‖/‖Δa_own²‖ per band reported, because realized size is not matched |
| a_frag | one Gaussian draw, rows of norm 0.25·‖gate_PG1(n)‖, 0.25·‖up_PG1(n)‖, no ΔW in it | (a_P, a_frag): f(n) = r_n is the neuron's fragility, a property of the neuron |
| a_neg | a(g − Δg, u − Δu) | (a_P, a_neg): same size and bases, opposite sign |
| a_offdiag | a_π at π_0(n) | (a_P, a_offdiag): floor |

Statistics per pair, per fold, fp32 within a batch and fp64 across batches, 10 folds:
- **r_n**: Pearson of the two activations.
- **r_pole**: Pearson of x^s, each sign.
- **r_tok**: r_n on tokens among the 64 commonest token ids, after subtracting a per-(id, neuron) mean fitted on calibration tokens. Answers E3: is retention only the marked token.
- **r_win**: r_n after subtracting each window's per-neuron mean. Removes shared topic and position.
- **r_clip**: r_n with |a| clipped on both sides at a_P's calibration 99.9th percentile for that neuron (`Hist`, `neurons_harvest.py:289`, kept for a_P only).
- **Dead poles**: Var(x) under 1e-8 of the layer's median in either side of any pair of a band's table, or under 500 active tokens: excluded from every term of that table, counted, reported per model. Poles alive in PG1 and dead in π0 are hop 2's largest losses, so their share stands beside Med.

**Med(band; pair)**: median of r over the shared non-dead poles. Reported beside it: 10th and 90th percentiles, energy-weighted mean, and the share of poles under the off-diagonal pair's 5th percentile. L0 and L17 are reported apart from any band.

**Bins.** For π_s: per layer, quintiles of log‖w_PG1(n)‖ × log e × log‖ΔW₂(n)‖, 125 bins, from calibration tokens; e = variance of a in PG1. For rank nulls: quintiles of log‖w‖ × log e, 25 bins, with no ΔW in them, because a null that holds the tested quantity fixed cannot fail.

**Named outputs.**
- T1 retention, hop 1, hop 2, both hops, per band and layer, every statistic.
- T2 own write against upstream, both hops: the split the literature does not have. "Upstream" holds everything except gate and up at layer ℓ, so it includes ℓ's own attention and norm.
- T3 own real against shuffled, Gaussian and sign-flipped. Read as a scale. It carries no label: the terms in `review_2026-11-04_critic_v1.md` §3 run both ways and none of them is about jobs.
- T4 charter. ρ_job(band) = partial Spearman of (1 − r_n(a_G, a_own¹)) on folds 0–4 and (1 − r_n(a_P, a_own²)) on folds 5–9, given (log‖w‖, log e, f). Disjoint folds remove shared sampling noise; f removes the shared neuron property and carries no write. Also median of r_n(a_G, a_π) − r_n(a_G, a_P): does π0 sit further from gemma-2b than PG1 does, neuron by neuron.
- T5 which poles fail: partial Spearman of (1 − r_n(a_P, a_own²)) and m₂ given e, per layer.
- T6 L17 stratum, if `INDEX-HELD`.
- T7 share of neurons whose mean changes sign, and the negative tail of r_n: a flipped neuron keeps its job mirrored and reads as lost at same-sign poles.

Scope: a is the input side. A neuron can keep a and have its readers change; cos_down(n) reports that, and S4's write includes the down column.

### 2.5 S4 — the held-out intervention on text

**Band choice (J2a's windows only).** D_b = NLL(`PG1[MLP(b)←PI0]`) − NLL(PG1) on test windows, hw_b its 95 % paired window half-width. Banked scale: 1.34 and 1.41 nats at B1, B2 (ERLANGEN X, n = 32). B* = the band of B1, B2, B3 passing G-DEAD with the largest D_b, if D_b ≥ 6·hw_b. Otherwise `NO-ROOM`. If B* = B3, NLL above ln(256,000) = 12.45 nats measures overconfidence as much as lost text, so the RFP-B and cloze reads carry more weight in the sentence.

**Map.** r_own(n) = r_n(a_P, a_own²), all 10 folds. It reads the own write, on PG1's stream, which is what the intervention does. Baselines: cos_w(n) = cos(w_PG1(n), w_PI0(n)), a weight-only map at CPU cost; m₂ = m₂ⁱⁿ + m₂ᵒᵘᵗ.

**Sets (J4a `neuronlineage_sets`, CPU, hash committed before any sealed read).** Per layer of B*:
- r_res(n): the residual of the rank of r_own after least squares on log m₂ⁱⁿ, log m₂ᵒᵘᵗ, log e, rate, and the squares of those four. These are pre-write or write-size covariates. Realized write size is left out on purpose: a job change costs text through it, so holding it fixed would remove the effect under test (C16).
- **LOW**, **HIGH**: bottom and top thirds of r_res. Equal count, no neuron dropped.
- **RAND_i**, i = 1..5: uniform random thirds of the layer, seed 1337 + i.
- Head-to-head, unresidualized, equal count: bottom and top thirds of r_own, of cos_w, of m₂.
- Reported, not matched: realized(n) = RMS over tokens of ‖a_own·d_π(n) − a_P·d_P(n)‖ from J3c's sums, summed per set. ‖stream(arm) − stream(PG1)‖ at the last layer of B* for LOW and HIGH on calibration tokens, because writes in one layer act together. This is the realized audit of repo rule 8.

**Arms (J4b `neuronlineage_restoretext`, NEW `restore_gemma_neurons`, shape of `unite_swap.restore_neurons:145`).** `PG1[S←PI0]` for S in LOW, HIGH, RAND_1..5, the six head-to-head sets, all of B*; PG1. 15 arms. S writes up and gate rows and the down column.

**Primary.** NLL on WV, per window, in nats, windows of BOS + 1023. **Δ = NLL(`PG1[LOW←PI0]`) − NLL(`PG1[HIGH←PI0]`)**. Secondary, on PG1, LOW, HIGH, B* only: RFP-B and cloze on D.

**Room on controls, before LOW and HIGH are opened (`--phase s4-room`, WV).** E = ½·(mean_i NLL(`PG1[RAND_i←PI0]`) − NLL(PG1)): half of what a random third costs. sd_R = sd over i of NLL(`PG1[RAND_i←PI0]`). `NO-ROOM` if E < 2·hw(RAND₁ − RAND₂). Ceiling: NLL(`PG1[B*←PI0]`) − NLL(PG1) on WV.

**Head-to-head contrasts.** Δr = NLL(bottom r_own) − NLL(top r_own). Δcos = NLL(bottom cos_w) − NLL(top cos_w). Δmass = NLL(top m₂) − NLL(bottom m₂).

### 2.6 S5 — actions (only after `MAP-PREDICTS`)

**J5a `neuronlineage_use`.** PI0-POLICY in the joint forward, called directly, because `sample_actions` is under `no_grad`. Discovery frames. x_t = t·z + (1−t)·A, z fixed per frame, seed 1337, A the normalized dataset chunk, the `NOISE_AT_ONE` convention. t in {0.9, 0.5, 0.1}. v = velocity on the first 14 dims. u_j, j = 1..8, fixed unit vectors, seed 1337. grad_j = ∂(u_j·v)/∂a at the `mlp.down_proj` input of the PaliGemma layers, by `retain_grad`, fp32. At L17 `.grad` must be None: asserted, never mapped to 0 first.
- **U(n)** = mean over frames, t, j of (Σ_x (a_restore(x) − a(x))·grad_j(x))², x over prefix tokens, a_restore = PG1's weights on π0's h. U is the first-order squared change of projected velocity if neuron n alone were restored. For a set, signed terms are summed before squaring.
- Ũ = U / (mean a² on frames · ‖d_π(n)‖²).
- **Validity.** 200 neurons drawn uniformly at each of L5, L11, L16, one real single-neuron restore, 8 frames, t = 0.5: Spearman of first-order against measured, within that random group, per layer. Second task for use: `lerobot/aloha_static_coffee`, 25 frames, reported beside.

**J5b `neuronlineage_restoreact`.** Inside LOW, split at the median of Ũ into **LOW-USED**, **LOW-IDLE**; **RAND-A_i**, i = 1..3, uniform random sets of LOW-IDLE's size from B*. Arms on PI0-POLICY, restore direction, sealed frames, 4 noises as J1b: each set, all of B*. Deviation(arm) = mean over frames and noises of ‖A_arm − A_PI0‖₂ / √(14·50), normalized action units, first 14 dims, same noise on both sides. D_noise (two draws) is reported only: `act10` RMS near 0.7 makes it too large to be a line. Text on WV: PI0†, `PI0†[LOW-IDLE←PG1]`, `PI0†[RAND-A_i←PG1]`.

**Exploratory.** h banked for PG1 and PI0 weights in π0's prefix shell on the 100 discovery frames, about 82,000 tokens: r_n there. It bounds how far text-shell retention says anything about real inputs. Error against dataset actions, if G-FIT-ACT passes.

## 3. Design

| stage | jobs | answers | predictive / novel / practical | runs if |
|---|---|---|---|---|
| S0 | J0a, J0b | Which weights are π0, who is its parent | none / high / high | always |
| S1 | J1a, J1b | Is N17 action-silent as deployed | low / low / high | always |
| S2 | J2a | Does restoring N17 bring text back | medium / high / high | always |
| S2b | J2b | Depth curves | none / medium / none | not after `L17-ONLY(READING+RECALL)` |
| S3 | J3a–c | Per-pole table; charter | low / medium / none | same |
| S4 | J4a, J4b | Does the map predict intervention | high / medium / medium | same, and room |
| S5 | J5a, J5b | Text back at low action cost | medium / medium / high | `MAP-PREDICTS` |

**The cheapest decisive piece is S0 + S1 + J2a: about 5 GPU-hours.** It can change how every π0 text number in the repo is read. Everything after it is new measurement that runs only if that piece leaves the question open.

Not in this run: shared drivers, π0.5, any training, F items, a LIBERO rollout (`pi0_base` has no LIBERO stats and its cameras do not match the env, PLENUM §4.3). **Shared drivers** go to a successor: the driver forecast has no verdict here, is exploratory on Olmo-3 inside one checkpoint, and needs `ARCH["gemma"]` and a prefix-shell capture. If S4 lands `MAP-PREDICTS`, the successor has a set of neurons to ask it about, and it must read a non-monotone shape (2205.09029) and attention's share.

## 4. Data

- **Text corpus.** `B/results/neurons/w1/q4b/1/out/corpus/corpus/docs.jsonl.gz` (fields `i`, `shard`, `band`, `text`; `allenai/dolma3_mix-6T-1025-7B` at `2ca900fbe14e…`, manifest sha `0c99a8e86856f1d9…`; 34,789 documents). **J3a `neuronlineage_tokenize`** (NEW, CPU) tokenizes with the gemma-2b tokenizer, `gemma1` in `TOKENIZERS` (`neurons_corpus.py:44`). Documents capped at 20,000 tokens (one document holds 1.04M).
- **Folds.** fold = int(sha1(str(i))[:12], 16) mod 10. Each fold's documents are ordered by sha1(str(i)), not file order (file order puts every fold's test tokens in the first 13–18 of 50 directories), then concatenated and cut into 2048-token windows on their own, so no window spans folds. First 300,000 tokens of a fold are test, next 50,000 calibration. 3.0M test, 0.5M calibration. `tokens.npy` sha256 recorded.
- **Second corpus.** 0.5M tokens of `wikitext-2-raw-v1` train after δ₁₇'s tokens, pairs (a_P, a_π), (a_P, a_own²) only. Hash folds of one corpus vary little, so this is the read on corpus choice.
- **MMLU.** `cais/mmlu` config `all`, revision `c30699e8356da336a370243923dbaf21066bb9fe`, RELEARN's split; `revision=` added at `text_eval.py:278, 711`.
- **RFP.** `read_from_passage.build_synth(20260620, 4000)`; assert the first 2,000 items' `content_hash` equals the bank's; drop and count RFP-B items whose `item_hash` is in RFP-A.
- **WV.** Sealed for S4: J2a and everything before J4b read test and train splits only.
- **δ₁₇, δ₁₂.** First 120,000 tokens of `wikitext-2-raw-v1` train at `b08601e…`, disjoint from every read.
- **Robot observations.** If P-OBS moves to `lerobot/aloha_static_coffee`, J5a and J5b use it, and J1b's read stands. `lerobot/aloha_static_cups_open` at `d793c969cf716001dcca18a0842c3d7e9de9e41b`: 50 episodes, 20,000 frames, 50 fps, 509 MB, `cam_high`, `cam_left_wrist`, `cam_right_wrist`, `cam_low`, state and action 14, task `Pick up the plastic cup and open its lid.`, not gated. Not in S3: J1a banks it to `B/results/neuronlineage/obs/1/`. Even episodes discovery, odd sealed. 4 frames per episode at fixed quantiles: 100 + 100. J1b uses 64 discovery frames.
- **Observation transform.** openpi `aloha_policy.py`, `AlohaInputs(adapt_to_pi=True)`: `_joint_flip_mask() * state`, `_gripper_to_angular` on dims 6, 13; `cam_high` → `base_0_rgb`, `cam_left_wrist` → `left_wrist_0_rgb`, `cam_right_wrist` → `right_wrist_0_rgb`, `cam_low` unused. State normalized by `gs://openpi-assets/checkpoints/pi0_base/assets/trossen/norm_stats.json` (mean, std; 2,797 B, anonymous read) and padded to 32. Prompt stripped, with newline, max 48 tokens.
- **Action target** (G-FIT-ACT and x_t): `_encode_actions_inv(adapt_to_pi=True)`, delta on joints by `make_bool_mask(6, -1, 6, -1)`, normalized by the same stats, 50-step horizon at 50 fps, as `LeRobotAlohaDataConfig`.
- **Pairing.** Items by position, asserted by hash. Frames by (episode, index). Tokens by stream position. Windows by index.

## 5. Controls — each tied to a claim

| readout | fit on both sides | positive control | identity pair | null or shuffle |
|---|---|---|---|---|
| S0 | header shapes, key count | L16 moved across U3 steps | pt-224 against itself: rel 0, equal hashes | planted one-element change flips the hash |
| S1 | G-ACT10 | MLP(16) write changes actions | unmodified twice: `torch.equal` | exact, none needed |
| S2 | G-PRE on four hosts | PG1 above FLOOR on RFP-A by ≥ 0.20 | arm with nothing swapped equals its host per item; G-RESTORE | FLOOR 0.269; PG1 + matched Gaussian 0.270; Fall's two structured controls |
| S3 table | G-G0 on matrix products; G-DEAD | G-DOSE: Med falls with ε; G-PLANT | self pair r = 1 within 1e-6 | a_offdiag; a_perm |
| S3 C0 | shapes, 54 matrices | planted ΔW₂ = ΔW₁ on 30 % of rows gives ρ_w > 0 | ΔW₁ against itself ρ = 1 | binned permutation |
| S4 | G-PRE on PG1 | B* and RAND raise NLL on WV (room) | empty set equals PG1 per window | RAND_1..5; head-to-head maps |
| S5 | G-BRANCH; G-FIT-ACT | L16 restore moves velocity; G-USE | self D = 0 exact | RAND-A_1..3; `.grad` None at L17 |

## 6. Metrics and frozen decision rules

### 6.1 Gates (each registered failing input is a dry-run test; a test asserts that a failed gate changes the output label, except G-EAGER and G-STACK, which change the method)

| id | quantity | pass | if it fails | registered failing input |
|---|---|---|---|---|
| G-PIN | revision wrapper raises on None; resolved commit = pin; sha256 of each weight file; `tokenizer_parity`; head-row cosine of RELEARN §6.1 | all | raise; P-PIN | call without revision; head rows rolled |
| G-KEYS | J0a normalizer: each file gives exactly the expected key count | equal | raise | a film file through `remap_backbone_lm` |
| G-PRE | GEMMA ppl 11.7903 ± 2 %; PG1 ppl 22.2218 ± 2 % (wrapper value, so P-PRE covers a shell gap); PI0 cloze on D ≥ 97 % right/wrong agreement with PCR `pi0.cloze_per_item`, accuracy within 0.5 point; RFP-A: GEMMA 0.995, PI0 0.250, FLOOR 0.269 each ± 0.02; PG1 0.6325 ± 0.05 (VLM value, no bare-shell anchor exists) | all | P-PRE | ppl 3 % off; 90 % agreement |
| G-EAGER | sdpa against eager on 8 windows, each bare model, max abs logit difference | ≤ 1e-2 | eager everywhere; rate re-read | difference 0.1 |
| G-G0 | matrix-product a against the model's own a at the `down_proj` pre-hook, one batch per job | ≤ 1e-2 of layer max (`G0_TOL`) | raise | wrong h layer; gate and up swapped |
| G-RESTORE | after each arm, all parameters bitwise equal the host snapshot; no-swap arm `max_abs_delta` 0 | both | raise | one element left changed |
| G-ACT10 | GESTALT shim at its pin, its 64 frames rebuilt by `probe_manifest` (sha `3be92e1ba6e40891`), `GF.probe_noise`: element-wise against `act10` | max abs ≤ 1e-3 | frames rebuilt and a miss: STOPPED(G-ACT10). Frames not rebuildable: P-ACT10 | noise seed changed |
| G-STACK | PI0 logits on 8 windows, lerobot stack (fp32) against harvest stack (bf16) | max abs ≤ 0.1, a bf16 rounding line | P-STACK | one layer's weights changed |
| G-RANGE-S2 | gap on RFP-A | in [0.20, 0.50] | S2 does not count | gap 0.15 |
| G-RANGE-CLOZE | cloze gap on D; cloze Rise and RiseL | gap in [0.05, 0.20]; neither above gap + 2·hw | scope reads (READING) | gap 0.03 |
| G-CEIL-S2 | Rise, RiseL, Fall and ⁺ forms | none above gap + 2·hw | S2 does not count; shell defect | Rise 1.3 gap |
| G-DOSE | Med(band) at ε 0.25, 0.5, 1 | strict fall at each step beyond the jackknife half-width, and Med(0.25) − Med(1) ≥ 0.02, each band | band reads `NO-DYNAMIC-RANGE`; r_tok read in its place, exploratory | flat Med |
| G-PLANT | a_P with n permuted at L5 and L16: same-index Med within 0.05 of a_offdiag; undone ≥ 0.999 | both | S3 stops; indexing defect | undo skipped |
| G-SELF | self pair r within 1e-6 of 1 | all layers | raise | sums from different folds |
| G-DEAD | dead pole share in GEMMA, PG1 | ≤ 0.10 per band | band reported with its share; it cannot be B* | all-zero layer |
| G-RELIABLE | Spearman of r_res(n) between folds 0–4 and 5–9, within layer, in B* | median ≥ 0.5 | S4 does not count: the map is noise | shuffled folds |
| G-ROOM-S4 | D_b ≥ 6·hw_b on test windows; E ≥ 2·hw(RAND₁ − RAND₂) on WV | both | `NO-ROOM` | E = hw |
| G-BALANCE | summed m₂ⁱⁿ and m₂ᵒᵘᵗ, LOW over HIGH, per layer | each in [0.8, 1.25] | S4 does not count: the sets differ in mass | ratio 1.5 |
| G-CEIL-S4 | |Δ| | ≤ (NLL(`PG1[B*←PI0]`) − NLL(PG1) on WV) + 2·hw | S4 does not count | Δ twice the ceiling |
| G-SEAL | J4a's hash committed before J4b reads WV or RFP-B; LOW and HIGH unread before `--phase s4-room`; odd episodes unread before J5b; F never read | all | labels stamped SEAL-BROKEN, numbers exploratory | sealed file read early; an F item in a mask |
| G-SAMPLE | every §10 file of the stage has its sha and the three answers in `JOURNAL.md` before the label is written | all | that stage's label does not count | one file absent |
| G-BRANCH | velocity from the joint forward against the cached forward, same inputs | max abs ≤ 1e-4 | raise; S5 waits | t mismatch |
| G-USE | validity Spearman ≥ 0.5 within the random group, per layer; `.grad` None at L17 | both | P-USE; label `NOT-SEPARATED` | U from shuffled neuron ids |
| G-FIT-ACT | Pearson between predicted and dataset action chunks over discovery frames, against frames shuffled | lower CI above shuffle's 95th percentile | P-OBS | shuffled frames |
| G-READOUT | `metrics.json → readout_validity` per stage: fit, positive control, identity | all three | stage stamped DOES-NOT-COUNT | identity missing |

### 6.2 Thresholds

All frozen now, before any data: 0.70 and 0.30 of gap (RELEARN's locus bands); cloze scope 0.50 of cloze gap; rank effect floor 0.10 (under 1 % of rank variance); band room 6·hw; G-BALANCE [0.8, 1.25]. No PI0 number enters a threshold. E, sd_R and hw(RAND₁ − RAND₂) are computed from RAND arms before LOW and HIGH are opened. Room on banks: RFP-A half-width 0.026–0.028, so the lines at gap 0.384 are PI0† ≥ 0.546 and ≤ 0.338, both reachable. On cloze D the scope line is PI0† ≥ 0.310, 0.64 of the gap, reachable. A copy without binding reads RFP 0.50, Rise 0.65 gap: `PARTIAL`, not `L17-ONLY`. WV's paired window SD has no bank, so S4's room can only be read at `--phase s4-room`.

### 6.3 Verdicts, as a script runs them

```
S0  reads G-PIN, G-KEYS, G-SAMPLE, G-READOUT. Fail: DOES-NOT-COUNT.
  rel, res per pair; "b" = both sides cast to bf16
  port  := PORT-UNCHECKED if J0b read fewer keys than pi0's backbone LM count
           PORT-EQUAL elif every key rel(lerobot, JAX) <= 1e-5
           PORT-ROUNDING elif every key rel_b <= 1e-5
           PORT-DIFFERS(keys) otherwise
  parent:= PARENT-FOUND(C) if exists C: rel or rel_b <= 1e-5 on each of L17 q,o,up,gate,down
           PARENT-NEAR(C)  elif exists C: rel(pi0,C) < 0.5 rel(pi0,pt224) on L17 up,gate,down
           NO-PUBLIC-PARENT if every C read, else NO-PUBLIC-PARENT-AMONG-READ
  graph := pairs (pi0, U1 step 5632), (pt224, U3 step 4096)
           NO-MOTION if L16 up_proj res <= 3e-3 in either pair
           GRAPH-HOLDS elif every N17 tensor res <= 2e-3 and c agrees across N17 within 1e-3, in both pairs
           GRAPH-FALSE otherwise
  index := INDEX-HELD if L17 median per-neuron cos(pi0, pt224) > 99.9th pct of permuted, else INDEX-LOST
S1  reads G-PIN, G-ACT10 (or P-ACT10's replacement), G-SAMPLE, G-READOUT. Fail: DOES-NOT-COUNT.
  DOES-NOT-COUNT if unmodified reads differ or the MLP(16) read is equal
  ACTION-CHANGES if an N17 read differs
  else ACTION-SILENT
S2  reads G-PIN, G-PRE (after P-PRE), G-RESTORE, G-RANGE-S2, G-CEIL-S2, G-SAMPLE, G-READOUT. Fail: DOES-NOT-COUNT.
  95 % paired item bootstrap on RFP-A; g := gap
  L17-ONLY     if Fall.lo >= .70 g and Rise.lo >= .70 g
  L17-WHOLE    elif Fall.lo >= .70 g and max(RiseL, RiseL+).lo >= .70 g
  TWO-SITES    elif Fall.lo >= .70 g and max(Rise, Rise+, RiseL, RiseL+).hi <= .30 g
  BODY         elif Fall.hi <= .30 g and Rise.hi <= .30 g
  NON-ADDITIVE elif Fall.hi <= .30 g and Rise.lo >= .70 g
  PARTIAL      otherwise
  scope, for L17-ONLY on cloze Rise, for L17-WHOLE on cloze RiseL:
    (READING+RECALL) if G-RANGE-CLOZE passed and that cloze quantity's .lo >= .50 cloze_gap, else (READING)
  FALL-NOT-SPECIFIC stamped if either structured control's fall has a CI overlapping Fall:
    every written sentence then rests on Rise, and "N17 alone reaches the floor" becomes "a write of this size to L17 reaches the floor"
  OFFSET stamped if Rise+.lo > Rise.hi: the sentence states that the read needs the mean shift δ17
S3  reads G-PIN, G-EAGER, G-G0, G-SELF, G-PLANT, G-DOSE, G-DEAD, G-STACK, G-SAMPLE, G-READOUT.
  G-SELF, G-PLANT or G-G0 failed: raise, S3 stops.
  No verdict. Tables T1-T7, delete-one-fold jackknife, t(9), stamped with any other failed gate.
  Charter, per band, each of rho_job, rho_w-in, rho_w-out; nulls on the 25 rank bins:
    rho_job: COMPOUND if >= .10 and above the null's 99.9th pct; ELSEWHERE if <= -.10 and below its 0.1th pct; INDEPENDENT otherwise
    rho_w:   SAME-NEURONS, DIFFERENT-NEURONS, NO-RELATION by the same rule
    DOES-NOT-COUNT for a band with NO-DYNAMIC-RANGE
S4  reads G-PIN, G-PRE (after P-PRE), G-RESTORE, G-RELIABLE, G-BALANCE, G-ROOM-S4, G-CEIL-S4, G-SAMPLE, G-READOUT.
  NO-ROOM if G-ROOM-S4 failed; DOES-NOT-COUNT if any other failed; SEAL-BROKEN stamped if G-SEAL failed.
  95 % paired window bootstrap on WV
  MAP-PREDICTS         if Δ.lo > 0 and Δ >= E and Δ >= 2 sd_R
  MAP-OPPOSITE         elif Δ.hi < 0 and Δ <= -E and Δ <= -2 sd_R
  MAP-DOES-NOT-PREDICT elif -E < Δ.lo and Δ.hi < E
  UNRESOLVED           otherwise
  WIN-OVER-COS  if Δr - Δcos CI lower > 0; WIN-OVER-MASS if Δr - Δmass CI lower > 0  (head-to-head, equal count)
  REPLICATED if LOW costs more than HIGH on both RFP-B and cloze D, with CI excluding 0 on at least one
S5  reads G-PIN, G-BRANCH, G-G0, G-RESTORE, G-SAMPLE, G-READOUT. Fail: DOES-NOT-COUNT. SEAL-BROKEN stamped if G-SEAL failed.
  G-USE failed: NOT-SEPARATED.
  episode bootstrap on sealed frames, window bootstrap on WV; gain(S) := NLL(PI0†) - NLL(PI0†[S←PG1])
  TEXT-AT-LOW-ACTION-COST if Deviation(LOW-IDLE).hi < lower bound of mean_i Deviation(RAND-A_i)
                          and Deviation(LOW-IDLE) <= .5 Deviation(B*)
                          and gain(LOW-IDLE) - mean_i gain(RAND-A_i) has CI lower > 0
                          and gain(LOW-IDLE) >= E
  else NOT-SEPARATED
  ACTION-SHELL-UNVERIFIED stamped if G-FIT-ACT failed after P-OBS
Every label carries the S0 labels and PORT-UNCHECKED where set.
```

### 6.4 Pre-mortem: failures and the responses fixed now

- **P-PIN.** Rerun once on a fresh prefix; second failure STOPPED(G-PIN).
- **P-PRE.** PG1's ppl misses and the wrapper (`lacuna_shell.load_pg1:104`) reads 22.2218 ± 2 % in the same job → the OWN-EMBED shell is at fault: fix, offline gate, relaunch; second miss STOPPED(G-PRE). PG1's RFP misses 0.6325 ± 0.05 while ppl passes → record the bare-shell value as new; G-PRE counts as passed; gap uses it. Any other miss: relaunch once, then STOPPED(G-PRE).
- **P-S0.** HF refuses a gated repo (all Google repos are `gated: manual`; a job gets its token through `hf_online_setup`, SSM `/pg-lineage/hf-token`; the job account's access is checked before launch) → `UNREADABLE(repo)`, the job continues. GCS read fails → retry once; then `PORT-UNCHECKED`.
- **P-PARENT-FOUND(C), C a Google PaliGemma.** Cache C under a fresh prefix. C reads new numbers: RFP-A must clear FLOOR by 0.20 or C cannot be a text anchor and PG1 stays. Otherwise J2a runs with C as hop-2 host; PG1 → C is reported as its own hop. Budget + 2 GPU-h. `PARENT-NEAR(C)` adds C as one host, RFP-A and NLL only: + 0.5 GPU-h.
- **P-PORT.** Build PI0 from JAX; G-PRE's PI0 lines are read as new numbers; the record is retagged; all stages use it.
- **P-ACT10.** Only when frames cannot be rebuilt (`HuggingFaceVLA/libero` has no pinned revision in `probe_rows`): our integrator against lerobot's `sample_actions` on ALOHA frames, max abs 0 (GESTALT P5's check); the journal records the known-number gap. This cannot detect a stack mismatch, so every S1 label then carries `ACT10-UNREPRODUCED`.
- **P-STACK.** A stack difference → report it; each stage stays inside one stack; cross-stack comparisons are dropped.
- **P-USE.** U fails validity → drop U; LOW-USED and LOW-IDLE are not formed; J5b reads Deviation for LOW, HIGH, RAND-A (LOW's count), B*; label `NOT-SEPARATED`.
- **P-OBS.** G-FIT-ACT fails → try `lerobot/aloha_static_coffee` at `b144896f…` once with the same transform; if it fails too, S5 runs stamped ACTION-SHELL-UNVERIFIED. Sensitivity on these inputs is still defined. A claim about robot use is not written.
- **P-THROUGHPUT.** Estimated rate 170–570 tok/s, unmeasured. Smoke below 170 tok/s → 1.5M test tokens, logged.
- **Capacity, lost instance, OOM.** As RELEARN §6.4: `--type g6e.2xlarge`, retry every 3 min 4 times, then `g6e.4xlarge`; relaunch the unfinished unit on a fresh prefix; batch 8 → 4 on OOM, logged.
- **Any STOPPED(gate).** No later launch; what was measured is reported.

## 7. Statistical plan

Items: paired nonparametric bootstrap, 2,000 draws, seed 1337, one index vector per draw across arms (`swap_back.py:134-150` extended to many arms), percentile 95 % CI. Windows: same, by window. Frames: by episode. S3: delete-one-fold jackknife over 10 folds, t(9). The deleted unit is text, not a pole, and poles are a census, so Med is a smooth function of the fold sums. Rank statistics: 1,000 binned permutations, seed 1337. An item bootstrap does not sample RFP's fixed 5-shot prefix: stated.

**Confirmatory**, each at its stated α: the S2 label and the S4 label. S0 and S1 are exact checks. Everything in S3 is descriptive, and the charter label is a frozen description. S5 is a frozen conditional rule, reported beside S4. Per-layer maps carry BH at q = 0.05 over 17 layers.

Exploratory, stated now: **X1** block-rotated baseline, same random orthogonal block of 256 on both activations at L5, L11, L16, diagonal r against variance-weighted mean r_n (Gurnee 2401.12181, adapted to the diagonal; unpublished form). **X2** top-50 overlap by `TopK`. **X3** mutual best match on 100,000 tokens at L5, L11, L16: is the best match the same index. **X4** causal against bidirectional mask on 48-token windows, 0.5M tokens. **X5** the prefix-shell read of §2.6. Every band and layer is reported, whatever the sign.

## 8. Threats to validity

| threat | effect on the result | mitigation |
|---|---|---|
| Parent is not pt-224 | ΔW₂ and every PG1-relative number mix two hops | S0, P-PARENT-FOUND |
| lerobot file differs from JAX | floors measured on another object | J0b, P-PORT |
| A last-layer write of any kind reaches floor | Fall is not specific to π0's write | structured controls, FALL-NOT-SPECIFIC changes the sentence; Rise is the decisive number |
| RFP lifted by a copy without binding | L17-ONLY on a passage read alone retags a capability claim | scope rule; only `READING+RECALL` retags it |
| P17 or an offset holds the loss | false TWO-SITES | RiseL, ⁺ arms, OFFSET stamp |
| Bare causal shell is not π0's forward, nor PG1's | retention is a property of a shell the model never ran | scope stated: "given this text in this shell"; X4, X5 |
| Retention is token identity | embedding moved 0.006, and E3 says jobs are partly the marked token | r_tok; L0 apart |
| Shared topic or position | r high with no job | r_win |
| High diagonal from shared init | any r looks large | no claim rests on it; T3 gives scale; S4 decides |
| Few tokens drive Pearson; one document | 66 % of extreme examples from one document (repo note) | r_clip; 20,000-token document cap; jackknife over document folds; second corpus |
| Upstream drift confounded with own write | r at ℓ mixes both | a_own and a_up separate them; the map uses a_own |
| a is the input side | a kept while readers changed | cos_down reported; S4 writes the down column |
| Sign flip | mirrored job reads as lost at same-sign poles | T7 |
| C0 positive from activation rate | "same neurons" is busy neurons | partial on e, ‖w‖, f; binned null; e is text variance, a proxy for training activity: stated |
| S4 selection | LOW neurons are low-reliability, or larger writes | G-RELIABLE on r_res; residualized covariates; G-BALANCE |
| Realized write size differs between LOW and HIGH | expected: job change acts through it. A win could be write size at equal weight mass, not job change as such | it is the mediator, so it is reported, not matched; the sentence says "at equal weight mass and activity" |
| A weight-only map does as well | retention adds nothing | cos_w head-to-head, WIN-OVER-COS; the S4 sentence names which baseline it beat |
| Non-additive writes | a third of a band does nothing | E comes from RAND arms on WV, so the line is at the written set's own scale |
| ALOHA static is not π0's training mix; one prompt | action reads off-task, "use" is one sentence | G-FIT-ACT, P-OBS, second task for U; S5 states it |
| Software stacks differ | hook or forward differences | G-STACK, P-STACK |
| MMLU letter or cloze shells differ from the banks | anchors do not transfer | shell column in §0.2; G-PRE's tolerances name the shell |
| Attention carries most of a job's input | S4 writes MLP only | stated scope; band writes bound it |
| Banked anchors reproduce loosely | PCR against LACUNA agree 97.74 % on G, π0 sum-logprobs differ by median 0.65 nats | G-PRE on right/wrong; pass margin 0.74 point noted |

## 9. Runbook and blind protocol

### 9.1 Order

1. **S-A.** Tag `neuronlineage-s0-v1` on this file, so S0's rule and §11.1's priors are in a commit. Dry-run for J0a and J0b (identity pair, planted change, four key layouts, an empty key list reading PORT-UNCHECKED). Access check (§9.5). J0a, J0b on `r7i.xlarge`. Open the per-tensor samples. Write the S0 labels in `JOURNAL.md`; apply the branch by dated note in §0.3. S0 reads no contrast data: it fixes which objects exist.
2. **S-A.** Write all code, S1 to S5; `pytest`; `neuronlineage_dryrun` green with samples, every registered failing input fired; §9.2 re-verified. The user tags `neuronlineage-freeze-v1.0`.
3. **S-B.** J1a; J1b. Open samples, journal, S1 label.
4. **S-B.** J2a smoke: 3 arms, 50 items of each readout; open samples. J2a full. S2 label by script. Commit the §11.2 forecast row at tag `neuronlineage-forecast-v1`. **If `L17-ONLY(READING+RECALL)`, go to step 8.**
5. **S-C.** J2b. J3a. J3c smoke: rate, G-G0, G-EAGER. J3c full. J3b. Open samples. Tables and charter labels.
6. **S-D.** J4a; commit the set hash. J4b RAND arms, PG1, B*; `--phase s4-room`. Then LOW, HIGH and the head-to-head arms, once. S4 label. **If not `MAP-PREDICTS`, go to step 8.**
7. **S-D.** J5a on discovery frames; G-USE, G-BRANCH, G-FIT-ACT. J5b on sealed frames. S5 label.
8. **Close.** A different model reads the artifacts. `RESULT.md`, `CLAIMS.md`, figures, retags of §0.1. `result-review` follows.

### 9.2 NEW / REUSED record (re-verify lines at freeze)

| piece | status |
|---|---|
| `Hist`, `TopK`, G0 logic (`infra/pg/neurons_harvest.py:289, 252`) | REUSED |
| OWN-EMBED build (`ownembed_retention.py:29-78`), `remap_backbone_lm`, `_random_decoder_sd` (`vlat_retention.py:45`) | REUSED, `revision=` added |
| `text_eval.mmlu_cloze:677`, `mmlu_choice_logits:258`, `tokenizer_parity:548`; `read_from_passage.build_synth:88`, `passage_cloze:178` | REUSED, `revision=` and `item_filter` added and asserted; full head as banked |
| `unite_swap.copy_in`, `clone`, `mass`, `neuron_mass` | REUSED |
| `policy_content_readout.matched_dw_decoder`, `paired_item_bootstrap`; `gain_routing.matched_random_delta` | REUSED |
| `infra/pg/gestalt_field.py` `prefix_cache:85`, `field_eval:116`, `integrate:127`; lerobot `PI0Policy`, `PaliGemmaWithExpertModel.forward`, `compute_layer_complete` | REUSED at the §9.5 pin |
| ERLANGEN `ppl` closure (`erlangen_c6b.py:81-106`) | NEW copy |
| `gemma1` tokenization, fold cutter, document cap | NEW |
| `neuronlineage_keys.py`: key normalizer, tensor stats, bf16 cast | NEW |
| `neuronlineage_shell.py`: objects, arm builder, swap notation, δ₁₇, restore-exact check | NEW |
| `neuronlineage_lockstep.py`: h capture, matrix-product arms (18 products per layer), fold sums, r_n, r_pole, r_tok, r_win, r_clip, dead count, realized | NEW, core instrument |
| `neuronlineage_dw.py`: per-neuron ΔW, binned permutation, partial Spearman | NEW |
| `neuronlineage_policy.py`: ALOHA transform, stats injection, action target, joint-forward velocity, U | NEW |
| `neuronlineage_sets.py`: bins, r_res, thirds, RAND, head-to-head sets, `restore_gemma_neurons` | NEW (shape of `unite_swap.restore_neurons:145`) |
| 13 job wrappers under `infra/aws_pg/jobs/`: `neuronlineage_{l17hash,jaxport,obs,nopath,n17,curves,tokenize,dw,lockstep,sets,restoretext,use,restoreact}` | NEW |
| `studies/neuronlineage/scripts/analyze.py --phase {s0,s1,s2,s3,s4-room,s4,s5}` | NEW |
| `infra/aws_pg/jobs/neuronlineage_dryrun.py` | NEW. Weight-free 2-layer stub pair for every instrument and every registered failing input of §6.1, sample capture included, and a test that each failed gate changes the label |

### 9.3 Sessions

| session | content | stop point |
|---|---|---|
| S-A | S0, then all code to the freeze tag | tag `neuronlineage-freeze-v1.0` |
| S-B | S1, J2a | S2 label and forecast committed |
| S-C | J2b, S3 | tables and charter label committed |
| S-D | S4, S5 | S4 and S5 labels committed |

Every session ends at a job boundary with `HANDOFF.md`: run/unrun/parked count over the 13 jobs on its first line, open jobs with instance ids, exact next action.

### 9.4 Blind protocol

S2's rule is frozen before J2a. S3 has no verdict, so nothing is sealed there. S4: J4a's hash is committed before J4b reads WV or RFP-B. J4b writes PG1, B* and RAND arms first; `--phase s4-room` reads them and commits E, sd_R and hw; only then are LOW, HIGH and the head-to-head arms read, once. S5: odd episodes are read only by J5b, after S4's label is committed. Predictions go in the journal before each read, never backfilled.

Sample check, before any number from a stage is written down: open the samples and answer in the journal: is the input what the spec says; is the output in the expected format; is the scored quantity what the model produced.

### 9.5 Infrastructure

- `./infra/aws_pg/pg run <module> --args " ..." --budget-min N --type T --no-weights|--weights ... --s3-prefix results/neuronlineage/<job>/<attempt>`. No `--dry-run`: the offline gate is `neuronlineage_dryrun`. `.pgvenv` symlink in the worktree. Fresh prefix per attempt. Poll `metrics.json`. `boto3` is not in the job venv. `pg liveness`, `pg watch`, `pg audit`.
- CPU jobs: `r7i.xlarge` (r-family quota 16 vCPU). GPU jobs: `g6e.2xlarge` (one L40S, 44.7 GiB, 64 GiB RAM), explicit on every launch, at most 2 at once.
- π0 is not in `weights/hf/hub/`: `--no-weights` plus an explicit `aws s3 cp` in the job.
- **PI0-POLICY stack.** `lerobot[pi,dataset]` at `35339d31e53d`, the pin that made `act10` (`gestalt_field_job.py:145`), plus `av`; `transformers>=5.4,<5.6`; torch as stamped. Not `n5a_pi0_libero_eval._install`, which installs unpinned main. Bare-shell jobs: harvest stack. G-STACK compares them. Eager attention on every PaliGemma-class forward.
- **Access check before launch** (control plane, no weights): job-role read of the HF token, HEAD on `mix-224`, `mix-448`, `pt-448`, `pt-896` config files; anonymous listing of the four GCS `params/`.

## 10. Artifacts

- **Samples** at `results/<job>/<attempt>/samples/<readout>__<arm>.jsonl`. S0: per-tensor table for L16–17 per pair. S1: frame id, prompt as tokenized, first 3 action steps per arm, the max element difference, three camera frames as written to the model, for 8 observations. S2: prompt, top token and probability, four candidates with scores, gold, right or wrong, one right and one wrong per readout and arm; continuations P1–P3 for every arm; the same items through each arm. S3: 10 poles per band at retention deciles, each with top-10 contexts decoded in GEMMA, PG1, PI0, activations, marked token. S4: window text, NLL per arm, top token at 5 positions. S5: frame id, prompt as tokenized, first 3 action steps per arm, Deviation beside D_noise.
- **Per-item tables** beside each `metrics.json`; `controls.json`; `env.json`; `events.jsonl`; `data_manifest.json`.
- **Registry** `registry.json`: every figure and number → script, input hashes, DISCOVERY or CONFIRMATORY.
- **Figures.** F1 L17 tensors against every candidate. F2 the N17 pair on RFP and cloze, floor and ceiling drawn. F3 depth curves. F4 retention by layer: own, upstream, shuffled, Gaussian, floor, both hops. F5 hop 1 against hop 2 per band. F6 S4 arms with the RAND band. F7 action deviation with RAND-A, text gain beside it. Regenerate all after any correction.
- **Citations.** `LITERATURE_2026-11-04.md` carries the read tag; a citation enters `RESULT.md` only with its quote and location. openpi, lerobot and paper text in the audit came through a summarizing fetch: re-read raw before quoting.

## 11. Prediction grid

### 11.1 Author's priors, logged before any data (guesses; the grid is filled whatever lands)

| stage | prior | basis |
|---|---|---|
| S0 port | `PORT-EQUAL` or `PORT-ROUNDING` | conversion is uniform in the layer index; a scramble is ruled out on weights |
| S0 parent | `NO-PUBLIC-PARENT`, `GRAPH-HOLDS`, `INDEX-HELD` | audit §2.8 |
| S1 | `ACTION-SILENT` | `(_, suffix_out)` in `modeling_pi0.py`, line 619 at the pin |
| S2 | `TWO-SITES` or `PARTIAL` on RFP; NLL improves far more than RFP | ERLANGEN D 0.266; ERLANGEN X 9.31 nats on L12–17 |
| S2 bands | D_B3 > D_B1, D_B2 | ERLANGEN X |
| S3 | own-write retention well above upstream retention at L0–11, the gap closing at L12–16 | low-rank write; latloc |
| charter | INDEPENDENT on jobs; NO-RELATION on rho_w after the partial, with raw rank correlation positive | 2605.24846 note |
| S4 | `MAP-PREDICTS` without `WIN-OVER-COS`: a weight cosine does as well | UNITE F2; a is a function of the rows; realized write is left free |
| S5 | `NOT-SEPARATED` | no basis; the boring outcome |

### 11.2 RELEARN forecast

RELEARN is an unfrozen draft with no run. This forecast is committed at tag `neuronlineage-forecast-v1`, after J2a and **before RELEARN's J1a**, against its commit `bb0a67b5c`, and restated on `relearn-freeze-v1.0` with any change since listed. It keys on the label scoped by cloze, because RELEARN scores cloze. Units differ: RELEARN's S uses gemma-2b as ceiling at the same rung; S2 uses PG1. A restore of PG1 weights says nothing of learnability in 16M tokens, so each row is a directional guess, and LAST3 contains L17, so LAST-LAYERS can land from L17 alone.

| S2 label, first match wins | forecast of RELEARN step 2 |
|---|---|
| any S2 DOES-NOT-COUNT | no forecast |
| `L17-ONLY(READING+RECALL)` or `L17-WHOLE(READING+RECALL)` | LAST-LAYERS: ρ_last3 lower ≥ 0.70; READOUT fails |
| `TWO-SITES` or `BODY` | BODY: ρ_last3 upper ≤ 0.30 |
| otherwise | no forecast |

Unscored if RELEARN's step 1 is not RECOVERABLE, or if RELEARN does not run. RELEARN's run is a separate decision for the user.

### 11.3 Empty results grid (`GRID.md`)

| id | quantity | value | CI | label | prior landed? |
|---|---|---|---|---|---|
| Y1 | S0 labels, per-tensor table | | | | |
| Y2 | S1 label | | | | |
| Y3 | RFP-A: PG1, PI0, PI0†, `PG1[N17←PI0]`, ⁺ forms, RiseL; gap, Rise, Fall | | | | |
| Y4 | same on cloze D; NLL | | | | |
| Y5 | Fall's two structured controls | | | | |
| Y6 | D_B1, D_B2, D_B3, hw; B* | | | | |
| Y7 | curves T, P | | | | |
| Y8–Y10 | T1, T2, T3 per band | | | | |
| Y11 | T6 L17 stratum | | | | |
| Y12 | ρ_wⁱⁿ, ρ_wᵒᵘᵗ, ρ_job, median r_n(a_G, a_π) − r_n(a_G, a_P), per band; charter labels | | | | |
| Y13 | concentration of m₂ against UNITE's 5.1 %; T5; T7 | | | | |
| Y14 | Δ, E, sd_R, Δr, Δcos, Δmass, RFP-B and cloze replicate; realized and stream reads | | | | |
| Y15 | Deviation of LOW-USED, LOW-IDLE, RAND-A, B*; D_noise; text gain, LOW-IDLE and RAND-A | | | | |
| Y16 | RELEARN forecast scored | | | | |

## 12. Compute budget and references

Estimates, unrun, on `g6e.2xlarge` at $2.24208/h on demand unless noted. A smoke's rate replaces the row it prices, in the journal.

| stage | content | estimate |
|---|---|---|
| S0 | J0a 0.25, J0b ≤ 1.5, `r7i.xlarge`, CPU | 1.75 instance-h |
| S1 | J1a, J1b, frames rebuilt for G-ACT10 | 0.7 GPU-h |
| S2 | J2a: 278,136 prompts at 20–41/s, plus 0.6 h for NLL, letter, swaps | 2.5–4.5 GPU-h |
| **decisive piece** | | **3.2–5.2 GPU-h** |
| S2b | J2b: 10 arms × 15,616 prompts | 1.2–2 GPU-h |
| S3 | J3a, J3b CPU 1 instance-h; J3c 4.5M tokens in all, 18 matrix products per layer, 170–570 tok/s, unmeasured | 1.5–3.5 GPU-h |
| S4 | 15 arms × NLL on WV, about 270,000 tokens; 4 arms × RFP-B and cloze on D | 2.2–2.8 GPU-h |
| S5 | J5a 100 frames × 3 t × 8 projections, validity 600 forwards; J5b 6 arms | 2–3 GPU-h |
| total if all stages run | | 10–16 GPU-h, ceiling 20 GPU-h, about $25–45 |

**References.** Parents and repo paths as cited. Papers, with read status in `LITERATURE_2026-11-04.md`: 1711.05611, 2106.04935, 2501.02688, 2509.00328, 2512.01797, 2606.19297, 2205.09029, 2608.08107, 2605.12290, 2605.11426, 2007.07400, 2401.12181, 1511.07543, 2410.24164, 2504.16054, 2505.23705. Essay: Cammarata, Neural Networks Are Already Clean, 2026-10-15.
