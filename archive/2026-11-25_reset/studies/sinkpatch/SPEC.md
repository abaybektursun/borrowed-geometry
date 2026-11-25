# SINKPATCH — pre-registration (2026-09-06)

Successor to STAGEDIFF (`studies/stagediff/SPEC.md`, frozen at `stagediff-freeze-1`). **Does restoring the
parent's first-position residual state in a robot-fine-tuned MolmoAct2 checkpoint return the plain-text
capability the fine-tune lost, beyond a random-position patch and beyond a calibration of the output
distribution?** Three cells, about one GPU-hour, and one offline reading of the banks already on disk.

## 0. Status and provenance

| item | value |
|---|---|
| status | PRE-REGISTERED. To be frozen at tag `sinkpatch-freeze-1` after the Phase 2 gate (dry-run green) and before the first launch. Rules in §6 decide the headline; anything changed after the tag is a dated entry in §15 and is exploratory. |
| repo base | branch `stagediff` at `40927d60` (worktree `../interp_research-stagediff`; one writer) |
| parent documents | `studies/stagediff/SPEC.md` §15.20; `studies/stagediff/results/RESULTS.md` R3; `studies/stagediff/results/REVIEW_2026-09-05.md` (D3, P3); `studies/stagediff/PLAN_2026-09-05_REMEDIATION.md` §11 (the director's fifth pass, Q1–Q2); the goal text of 2026-09-06 (three directions, their controls, the refuting observation, the held-out prediction) |
| external sources | Choi & Kim, *Text Capability Loss in Vision-Language Adaptation: An Attention-Sink Diagnosis*, arXiv 2609.00746 (html read for §3.1–3.2, §4.3, §5: pairs, Sink Strength, negative repairs — §13); Chen, Lin, Yao, *Attention Sinks Induce Gradient Sinks*, arXiv 2603.17771 (abstract); Sun et al., *Massive Activations in Large Language Models*, arXiv 2402.17762 (html read for §2.2, §3, §4.1, Table 3, App. A.2 — §13) |
| budget | ≈ 1 GPU-hour on one L40S (§12); laptop analysis of banked tensors for Direction 2 |

**Terms.** *Checkpoint* C3 `allenai/MolmoAct2-Pretrain`, C4 `allenai/MolmoAct2`, C5 `allenai/MolmoAct2-LIBERO`,
C6 `allenai/MolmoAct2-DROID` (HF shas pinned in `infra/pg/stagediff_models.py` ROSTER). *Hop* H4 = C3→C4
(insulated post-train), H5 = C4→C5 (LIBERO), H5′ = C4→C6 (DROID). *Band* = block outputs 12..31 of 36
(`SM.BAND`). *Shared prefix* = vocabulary ids 0..151 668 (`V_SHARED`). *Start token* = `<|im_end|>` (151645),
prepended to every prompt of C1..C6 as their processors do; it sits at absolute position 0. *Position-0
state* s_ℓ = the residual at the block-ℓ output at absolute position 0. Under causal attention with content
position ids it depends only on the start token, so it is the same vector for every prompt of a
checkpoint. *First content token* = absolute position 1, the first token of the prompt proper. *Attention
sink* = the position whose residual attains a norm far above the others' (a massive activation, Sun et al.
§2.2) and which receives most of the later positions' attention mass (Sun et al. §4.1).

**Correction of record, stated here first.** The STAGEDIFF trace banks store content positions 0..4
*after* the start token (`stagediff_lens.capture`: `idx = p + bos_offset`). Their "position 0" is the first
content token, absolute position 1; the start token itself was never banked. The statements "δ̄ ⊥ μ_C at
DROID is a first-position shift, position-0 share 0.99" (RESULTS.md R3, REVIEW D3/P3, CLAIMS S-13) are
therefore statements about the first content token, and REVIEW_2026-09-05.md line 46 ("its content
position 0 is the sink") is wrong for C1..C6 — it holds only for C0, which runs without a start token. The
goal text's "DROID's shift is 99 % at position 0" inherited that wording. This study measures both
positions separately, and the correction is propagated to the STAGEDIFF documents as a dated addendum
(§9 step 8).

What the banks do show (read on 2026-09-06 while checking the bank layout, before this spec was written;
mean residual norm over 200 windows; the last row is the across-window spread at bank position 0):

| layer | position | C0 (no start token) | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|
| 12 | first content token | 5815 | 84 | 98 | 158 | 403 | 488 | 796 |
| 12 | content positions 1..4 | 51–54 | 56–57 | 57 | 58–59 | 59–64 | 55–64 | 56–65 |
| 31 | first content token | 6033 | 335 | 361 | 533 | 780 | 824 | 1200 |
| 31 | content positions 1..4 | 381–401 | 387–410 | 382–430 | 412–490 | 392–572 | 345–433 | 390–555 |
| 12 | std/mean at the first content token | 0.14 | 0.54 | 0.71 | 5.7 | 4.1 | 3.5 | 3.3 |

For C0 the first token is the sink (norm ≈ 6000, input-independent). For C1..C6 the first content token
carries a secondary massive activation in a subset of windows (the spread exceeds the mean several-fold;
one window in four starts at a document heading), and that subset's weight grows along the lineage. The
start-token state of C1..C6 is unmeasured; the job banks it (§2.4).

## 1. Question, decision, hypotheses

**Question.** At the robot-only hops H5 and H5′, does patching the parent's position-0 state into the
child at every band layer recover the child's wikitext loss and its strict single-token accuracy, more
than patching the parent's state at a random content position, and more than a bias-and-temperature
calibration of the child's output distribution?

**Decision.** *Sink patch wins at H5′ more than at H5* → the DROID loss is in part a first-position
(sink-state) effect; the practical remedy to test next is a position-0 state transplant at inference (a
one-vector-per-layer fix), and the successor question is which weights move the sink. *Sink patch does
not beat the random-position patch or calibration* → the position-0 story is wrong; the loss sits in the
content positions' computation or in the output distribution, and the successor is a position × layer
patching map. *Calibration alone matches every patch* → the loss is an output-prior shift on these
readouts, and the mechanism question is moot for them.

**Hypotheses** (on the primary readout, §2.1; each with the observation that refutes it):

| id | claim | refuting observation |
|---|---|---|
| H_sink | The position-0 state carries the loss: R(bos_parent) ≥ 0.5, above the random-position patch and above calibration. | R(bos_parent) − R(posrand_parent) has upper CI ≤ 0, or R(bos_parent) − R(calib_best) has upper CI ≤ 0 (the goal's refuting observation). |
| H_pos1 | The first content token's state carries it (where the banked shift sat): R(pos1_parent) above the random-position patch. | R(pos1_parent) − R(posrand_parent) has upper CI ≤ 0. |
| H_content (boring 1) | The loss is spread over the content positions: every single-position arm is small and only the all-position patch is large. | Any single-position arm reaches R ≥ 0.5 with its lower CI > 0.25. |
| H_prior (boring 2) | The loss is an output-distribution shift: calibration alone recovers ≥ 0.5 and no patch arm beats it. | A patch arm exceeds calib_best by ≥ 0.25 with the difference's lower CI > 0. |
| H_downstream (boring 3) | The child's layers 32..35 and head undo any band-level repair: the all-position patch itself recovers little. | R(all_parent) ≥ 0.5 (the ceiling gate G4 passes). |

H_sink and H_pos1 may both hold (two positions each carry a share). H_content is the null for both.

**Held-out predictions, written before any measurement of this study:**

- **P1 (clean, held out).** R(bos_parent) at H5′ exceeds R(bos_parent) at H5 on the primary readout. If
  LIBERO recovers as much as DROID, the position-0 story is wrong (goal text). Decided by
  `interval_compare` on the two hops' independent bootstrap draws (§7).
- **P2 (clean, held out).** The relative shift of the position-0 state, ‖s_C − s_P‖ / ‖s_P‖, band median,
  orders H4 < H5 < H5′. Never banked; measured on GPU by the job (§2.4).
- **P3 (DISCLOSED, not clean).** From the existing banks, the relative shift of the mean first-content-
  token state orders H4 < H5 < H5′ (the goal's "small at the insulated hop, medium at LIBERO, largest at
  DROID"). The norm table in §0 was seen before this line was written; it already suggests the C3→C4 norm
  change (158 → 403) is not small. P3 is therefore reported as a discovery reading, not as a prediction.
- **P4.** The sink patch recovers less than a quarter of H4's loss (R(bos_parent) < 0.25 at H4): the
  insulated hop is the specificity control. No refutation follows if it fails; the scope of the effect
  widens and is reported as such.
- **P5.** The identity arm changes nothing (G1) and the random-vector sink destroys accuracy
  (R(bos_random) < −0.5): the position-0 state is load-bearing in every checkpoint, which is Sun et al.'s
  Table 3 result on this lineage, not a finding of this study.

## 2. The measurement

### 2.1 Primary readout — B3, wikitext-2-raw mean NLL

- **Quantity.** Per-token cross-entropy (nats) of the model's own next-token prediction on the wikitext-2
  raw test text, exactly the STAGEDIFF B3 protocol: `"\n\n".join` of the non-empty lines, the first
  120 000 tokens, windows of 2048 tokens (59 windows; the last has 1216), each window encoded by
  `StageForward._encode([win_text])` (start token prepended, batch 1, no padding), targets = the window's
  own tokens located by `text_eval._shell_text_block`, first target scored from the start token.
- **Items and pairing.** One item = one window. Windows 0–4 are the fit set (calibration parameters);
  windows 5–58 (54 windows) are scored. Every arm sees every window; the same window is paired across arms
  and across parent and child.
- **Before/after models.** H5′: parent C4 `e432d85f`, child C6 `d8c1abd8`. H5: C4 → C5 `0d24a92b`. H4: C3
  `a05effca` → C4.
- **Summary.** Per-window per-token mean NLL; the arm's value is the unweighted mean over the 54 scored
  windows (weights differ only by the absent last window). Recovery R_arm = (NLL_child − NLL_arm) /
  (NLL_child − NLL_parent), paired per-window bootstrap, 2000 draws, seed 1337 (`boot_recovery` on the
  window vectors). Absolute NLL of every arm is reported beside R.
- **Room (control data, W1 per-window artifacts `results/w1/bat-C*/2/out/per_item/B3_clean.json`).** Loss
  on the scored windows: H5′ 0.395 nats (SE 0.0096), H5 0.287 (SE 0.0046), H4 0.125 (SE 0.0036). Two SE of a
  recovery fraction ≈ 0.03–0.06 of R: a 0.25 clause has room at every hop.

### 2.2 Secondary readout — B1-beh, strict single-token accuracy and entropy

- The 255 STAGEDIFF B1-beh prompts (`stagediff_items.beh_items`; file shas frozen there); strict `correct`
  on the 136 items whose target is one token in context (63 discovery / 73 confirmation); `correct_first`
  on all 255; entropy of the next-token distribution over the shared prefix (nats) on all 255. Start token
  prepended; batch 1 for every arm including clean (§8 T3).
- Recovery on the confirmation strict items with `boot_recovery`; discovery printed by the job,
  confirmation sealed (`metrics.sealed`) until the verdict. Room: the W1 confirmation losses are 9 items
  (H5′: 0.301 → 0.178) and 7 items (H5: 0.301 → 0.205) of 73; one item is 0.11–0.14 of R. B1 recovery
  labels therefore carry a one-item statement and never overrule B3.

### 2.3 Arms (child resident, parent resident; hooks on the child's block outputs)

Layer set = band 12..31 unless stated. A hook on block ℓ's forward output replaces the residual at the
named absolute positions with the source vector, fp32 arithmetic, cast back to the model dtype.

| arm | positions | source of the replacement | what it adds |
|---|---|---|---|
| `clean` | — | — | the child as run (batch 1) |
| `bos_self` | 0 | the child's own position-0 state, captured on the same prompt | identity: the hook path changes nothing (gate G1) |
| `bos_parent` | 0 | the parent's position-0 state, captured on the same prompt | **the sink patch** |
| `bos_parent_unrelated` | 0 | the parent's position-0 state captured once on the fixed text `The committee will meet on Tuesday to review the budget.` | the goal's content control; equal to `bos_parent` if the state is prompt-independent (gate G3 measures it) |
| `bos_rescaled` | 0 | the child's own state scaled per layer to the parent's norm | norm-only repair: is the shift a magnitude or a direction? |
| `bos_random` | 0 | Gaussian vector (seed 1337 + ℓ) at the parent's per-layer norm | destructive null: the position is load-bearing (P5) |
| `pos1_parent` | 1 | the parent's position-1 state on the same prompt | the position the banks pointed to (H_pos1) |
| `posrand_parent` | one p ~ U{2..n−2} per item (seed 1337 + item index) | the parent's state at p on the same prompt | **the structured control**: one position, same operator, content position |
| `bos_pos1_parent` | 0 and 1 | the parent's states | the two candidate sinks together |
| `all_parent` | all | the parent's states | **ceiling**: everything the band can carry through the child's layers 32..35 and head (gate G4) |
| `bos_parent_alllayers` | 0 | the parent's position-0 state, layers 0..35 | dose: the full-depth sink transplant |
| `calib_bias` | — | child logits + b, b = mean(logits_P − logits_C) over the shared prefix on the fit set | **the calibration baseline** (oracle bias; uses the parent) |
| `calib_bias_temp` | — | (child logits + b) / T, T on the grid 0.50..2.00 step 0.05 minimising fit-set NLL | calibration with dispersion; `calib_best` = the better of the two on the scored set |

Items shorter than 4 tokens (start token included) have no admissible p and are skipped in
`posrand_parent`, counted in the artifact. The fit set for calibration is the B1 discovery half (all 126
prompts, last position) for B1 and the tokens of windows 0–4 for B3; parameters are fitted per readout.
Temperature does not change an argmax, so `calib_bias_temp` equals `calib_bias` on accuracy.

### 2.4 Sink diagnostics (both models, banked, no decision rests on them except P2)

- Position-0 state at every layer 0..35 for parent and child: norm, cosine(parent, child), relative
  shift ‖s_C − s_P‖ / ‖s_P‖, and the share of ‖s‖² on the three largest coordinates (description only;
  no coordinate claim is made — `CLAUDE.md` machine-and-money rule 4).
- Position-1 state on the 255 B1 prompts: mean norm per band layer, and the fraction of prompts whose
  position-1 norm at layer 12 exceeds five times the median norm of positions ≥ 2 ("massive" fraction),
  parent and child.
- Attention mass on position 0 is **not** measured (the models run with sdpa attention; Choi & Kim's Sink
  Strength needs attention probabilities). Stated as a limitation (§8 T7).

### 2.5 Direction 2 offline — first-content-token shift from the STAGEDIFF banks (all six hops)

`scripts/sinkpatch_banks.py`, laptop, banked tensors only. Per hop and band layer, at bank position 0 (the
first content token) and at bank positions 1..4: relative shift of the mean state ‖μ_C − μ_P‖ / ‖μ_P‖;
norm ratio mean‖h_C‖ / mean‖h_P‖; cosine(μ_C, μ_P); per model the massive fraction (share of windows whose
position-0 norm exceeds five times the median of positions 1..4). Output
`studies/sinkpatch/results/review/bank_shift.json`. Read against P3 (disclosed).

## 3. Design

The decisive experiment is one cell per hop: H5′ first (the hop the prediction ranks highest), then H5,
then H4. Each cell loads parent and child together (same transformers pin 5.9.0, both bf16 on one L40S),
runs the parent once per item to capture its block outputs at every position, then runs every child arm
on that item with the hooks reading from the capture. The same loop runs over the 59 wikitext windows.
Everything is paired per item and per window by construction.

What each extra piece adds: `bos_self` proves the hook path; `bos_random` proves the position matters at
all; `posrand_parent` is the matched structured null (one position, same operator); `bos_rescaled` splits
norm from direction; `pos1_parent` tests the banks' candidate; `all_parent` bounds what any band patch can
do; `calib_*` is the boring explanation; H4 is the specificity hop; Direction 2 puts the first-content-
token shift on all six hops for the price of a laptop script.

Not done here, parked with reasons: a third checkpoint's sink into the child (a third resident model;
budget), attention-mass measurement (needs eager attention), B2 MMLU cloze (four continuations per item at
batch 1 exceeds the budget; B3 is the powered readout), the vision hop H1 (start-token convention differs
across C0/C1).

## 4. Data

| item | value |
|---|---|
| B1-beh items | `infra/pg/stagediff_items.py` sets multihop / multilingual / order-ops, file sha256 asserted at load (`FILE_SHA256`); split by `Random(1337)` per set → 126 discovery / 129 confirmation prompts, 63 / 73 strict |
| B3 text | wikitext-2-raw-v1 test via `datasets`, joined and tokenised by the child's tokenizer; the parent's tokenizer is byte-identical on the shared prefix (`prefix_vocab_sha256` asserted equal) |
| fit / score | B1: discovery / confirmation; B3: windows 0–4 / 5–58 |
| forward parity | both models: start token 151645 at position 0, batch 1, content position ids, `use_cache=False`, bf16 weights, fp32 patch arithmetic and logits |
| contamination | the B1 files were checked against the fit corpora in STAGEDIFF (0 hits); wikitext-2 test is not in any checkpoint's stated training mix that we can verify — stated as unverifiable, identical across arms |

## 5. Controls, each tied to a claim

| control | arm | claim it protects |
|---|---|---|
| identity | `bos_self` | the hook writes the vector it is given and nothing else (G1) |
| destructive null | `bos_random` | the position-0 state is load-bearing (P5); anchors the floor of R |
| structured null, matched on count and operator | `posrand_parent` | "the position-0 state" is special, not "any parent state at any position" |
| content control | `bos_parent_unrelated` | the patch carries no prompt content (G3) |
| norm-only | `bos_rescaled` | direction vs magnitude of the sink shift |
| ceiling | `all_parent` | R is read against what the band can carry (G4) |
| best null of the boring kind | `calib_bias`, `calib_bias_temp` | an output-distribution fix does not do the same job |
| specificity hop | H4 cell | the effect belongs to the robot-only hops (P4) |
| known number | `clean` discovery accuracy vs W1 | the harness reproduces the banked number (G0) |

## 6. Frozen decision rules

**Gates (each stamps VOID in the artifact when it fails; the verdict reads them).**

- **G0 known number.** `clean` strict accuracy on the 63 discovery items equals the W1 value within two
  items: C4 23/63 (0.365), C5 14/63 (0.222), C6 13/63 (0.206), C3 28/63 (0.444). The W1 numbers came from
  batched bf16 forwards, this cell runs batch 1, so a one- or two-item flip is numerics; the verdict lists
  the per-item disagreements against the vendored W1 per-item file. Fail → the cell is VOID (harness
  changed), fix and rerun.
- **G1 identity.** `bos_self` vs `clean`: B1 top-1 agreement ≥ 0.98 on 255 prompts and B3 mean per-window
  |ΔNLL| ≤ 0.005 nats. Fail → every patched arm of the cell is VOID.
- **G2 loss present.** NLL_child − NLL_parent on the scored windows has a paired-bootstrap CI excluding 0
  (B3); the strict lost margin's CI excludes 0 (B1; else B1 recovery is N/A, as `boot_recovery` states).
- **G3 prompt-independence.** Relative difference between the position-0 state captured on a B1 prompt
  and on the unrelated text ≤ 0.01 at every band layer, for parent and child. Pass → `bos_parent_unrelated`
  is expected to equal `bos_parent` (agreement banked). Fail → the state is prompt-dependent, the content
  control is a real arm, and H_sink is read from `bos_parent_unrelated`.
- **G4 ceiling.** R_B3(`all_parent`) ≥ 0.5. Fail → magnitude clauses (≥ 0.5, ≥ 0.25) are VOID and every R
  is additionally reported as a fraction of R(`all_parent`); the control clauses and the P1 ordering are
  still read.
- **G5 samples.** For every arm × readout a right and a wrong example (B1) and the best and worst window
  (B3) were opened and the answers to the three sample questions are in the journal before any number
  is quoted.

**Outcome per hop on B3 (scored windows).** Rb = R(bos_parent), Rr = R(posrand_parent), Rc = R(calib_best),
R1 = R(pos1_parent). Differences of two R's are bootstrapped on the same window draws.

| label | rule |
|---|---|
| SUPPORTED (H_sink) | Rb ≥ 0.5 and lo(Rb − Rr) > 0 and lo(Rb − Rc) > 0 |
| PARTIAL | 0.25 ≤ Rb < 0.5 and lo(Rb − Rr) > 0 and lo(Rb − Rc) > 0 |
| REFUTED | hi(Rb − Rr) ≤ 0 or hi(Rb − Rc) ≤ 0 (the goal's refuting observation) |
| UNDECIDED | otherwise (a difference interval straddles 0, or Rb < 0.25 with both differences above 0) |
| VOID | G0, G1 or G2 failed |

The same table with R1 in place of Rb decides H_pos1 (control clause against Rr only). H_prior is
SUPPORTED when Rc ≥ 0.5 and no patch arm exceeds it by ≥ 0.25 with lo > 0. H_content is the label when
every single-position arm has hi(R) < 0.25 and Ra ≥ 0.5.

**Cross-hop prediction P1.** `interval_compare(draws Rb[H5′], draws Rb[H5], scale_b=1)`: "above" →
P1 confirmed; "below" → refuted; "undecided" → not resolvable at this n. If both hops are REFUTED, P1 is
moot and is said to be.

**B1 (secondary).** The same labels on the confirmation strict items, each printed with its one-item
statement (`one_item = 1/73` of accuracy converted to R). A B1 label never overrules a B3 label; a
disagreement is reported as such.

**Direction 2.** P2 and P3 are ordinal predictions; each is CONFIRMED if the band medians order as
predicted, REFUTED otherwise, with the numbers.

## 7. Statistical plan

- Paired bootstrap, 2000 draws, seed 1337, percentile intervals, for every R and every difference of R's
  (same draws). Independent-draw `interval_compare` for the cross-hop ordering.
- Multiplicity: three pre-registered contrasts per hop (Rb − Rr, Rb − Rc, R1 − Rr), two hops → six
  two-sided bootstrap p-values, BH q = 0.10, reported beside the interval rules; the interval rules
  decide the labels.
- Effect size against the null: R is already a fraction of the parent–child margin; absolute NLL and
  accuracy per arm are printed in every table (`CLAUDE.md` instruments rule 9).
- Seeds: the `posrand_parent` positions and the `bos_random` vectors are seeded and logged; a second seed
  is not run (budget) and the arms are labelled single-seed.

## 8. Threats to validity

| id | threat | effect | mitigation |
|---|---|---|---|
| T1 | the position-0 state is prompt-dependent (numerics, or a code path that lets padding reach it) | the content control is not vacuous | G3 measured; batch 1; `bos_parent_unrelated` run |
| T2 | the hook alters more than the named position (broadcast bug, tuple output mishandled) | every arm biased | `bos_self` identity gate G1; dry-run asserts the residual at the other positions is unchanged |
| T3 | batch-1 clean differs from the batched W1 clean (bf16 batch effects) | G0 false alarm | G0 tolerance one item; the discrepancy banked per item |
| T4 | the patch at band layers only leaves layers 0..11 with the child's sink | Rb underestimates a full transplant | `bos_parent_alllayers` dose arm |
| T5 | the parent's state at a random content position is a weaker perturbation than the sink state (norm ratio 10×) | the structured null is not energy-matched | stated; `bos_rescaled` and `bos_random` bracket the magnitude dimension; the claim is about the position, not the energy |
| T6 | calibration fitted on 5 windows / 126 prompts overfits or underfits | Rc misestimated | fit and score sets disjoint; two calibration arms; the fit-set NLL banked |
| T7 | no attention-mass measurement | "sink" is inferred from the residual norm and the position | limitation stated; Choi & Kim's Sink Strength not reproduced |
| T8 | 24 GB fallback instances (g5/g6) OOM with two 4B models resident | cell dies | budget flag; per-item capture freed; pivot §14.2 |
| T9 | the loss at H5 / H5′ is partly the start-token convention (STAGEDIFF E1) | R is convention-specific | every arm shares the convention; stated in scope |
| T10 | GQA: 8 KV heads read the position-0 state through shared projections | coordinate readings are not per-head | no coordinate claims |

## 9. Runbook and blind protocol

1. **Phase 2 gate.** `python -m infra.pg.sinkpatch` dry-run (stub model: hook writes exactly the named
   positions, identity arm exact, all-position all-layer patch reproduces the parent's last-layer
   residual, calibration fit recovers a planted bias); `python -m infra.aws_pg.jobs.sinkpatch_hop --dryrun
   --out <dir>` writes a full `out/` tree (metrics, per_item, samples for every arm, events, manifest).
   NEW/REUSED ledger (§10) verified against the tree. Then commit and tag `sinkpatch-freeze-1`.
2. **Journal entry** with the predictions P1–P5 copied and the launch time.
3. **Launch H5′** (`results/stagediff/w7/sink-H5p/1`) through `infra/aws_pg/stagediff_launch.sh w7`;
   poll `STATUS` and `metrics.json` only. When `metrics.json` shows G0 and G1 (discovery-visible), launch
   H5 and H4 (`sink-H5/1`, `sink-H4/1`). A failed gate → fix, new attempt number, never overwrite.
4. **Direction 2 offline** while the cells run: `scripts/sinkpatch_banks.py` on the seven banks; journal
   the numbers against P3 (disclosed).
5. **Collect** each finished cell under `studies/sinkpatch/results/w7/<cell>/<n>/out/`. **Open the samples**
   per arm (G5) and journal the three answers before reading any number.
6. **Verdict once.** `scripts/sinkpatch_verdict.py` reads the three cells, applies §6, fills the grid
   (§11), writes `results/verdict/verdict.json`, figures F1–F3; `scripts/sinkpatch_results_md.py` renders
   `results/RESULTS.md`.
7. **Checkers.** CK-1 (forward parity), CK-6 (samples), CK-7 (numbers vs artifacts) with the STAGEDIFF
   briefs, on the rendered results; FLAGs answered before the handoff.
8. **Propagate the correction of record** (§0) as a dated addendum: STAGEDIFF `SPEC.md` §15.21,
   `RESULTS.md` R3 note, `REVIEW_2026-09-05.md` line 46 note, `CLAIMS.md` S-13 wording.
9. **Handoff** `studies/sinkpatch/handoff/S1.md`; CLAIMS updated; run/unrun/parked counts in the first line.

**Blind protocol.** The job prints B1 discovery-half numbers and B3 fit-window (0–4) numbers only; B1
confirmation and B3 scored-window summaries go to `metrics.sealed`, per-item and per-window values to
`per_item/`. Nobody reads `per_item/` before the verdict script runs. The verdict runs once; a rerun after
a code fix is logged in §15 with the reason.

**Session plan.** One session: three cells, one offline script, one verdict. If the session ends
mid-way, the handoff file names the launched prefixes and the exact next step.

## 10. Artifacts and code ledger

Per cell `out/`: `metrics.json` (readouts per arm: B1 discovery summaries, B3 fit-window means; sealed:
the rest; controls: gates G0–G4, sink diagnostics, calibration parameters, seeds, timing), `per_item/B1-
beh_<arm>.json` (hash → correct, correct_first, entropy, top id, p_target, split), `per_item/B3_<arm>.json`
(window → [sum NLL, n]), `samples/B1-beh__<arm>.jsonl` (every record), `samples/B3__<arm>.jsonl` (best,
worst, one fill), `events.jsonl`, `manifest.json`.

| file | status | role |
|---|---|---|
| `infra/pg/sinkpatch.py` | NEW | `capture_all`, `PatchPositions`, `windows`, `window_nll`, `fit_bias`, `fit_temperature`, `_dryrun` |
| `infra/aws_pg/jobs/sinkpatch_hop.py` | NEW | the cell: loads both models, runs arms, banks |
| `scripts/sinkpatch_banks.py` | NEW | Direction 2 offline |
| `scripts/sinkpatch_verdict.py`, `scripts/sinkpatch_results_md.py` | NEW | §6 rules, grid, figures, render |
| `infra/aws_pg/stagediff_launch.sh` (`w7` case) | EDIT | launch |
| `infra/pg/stagediff_models.py` (`load_ckpt`, `StageForward`, ROSTER, BAND, V_SHARED) | REUSED | loading and the forward condition |
| `infra/pg/stagediff_items.py` (`beh_items`, `load_sets`, `smoke_subset`) | REUSED | B1 items |
| `infra/pg/text_eval.py` (`_shell_text_block`, `WIKITEXT_REPO`, `WIKITEXT_CONFIG`) | REUSED | B3 windows |
| `infra/pg/stagediff_stats.py` (`boot_recovery`, `interval_compare`, `bh_reject`) | REUSED | statistics |
| `infra/pg/stagediff_bank.py`, `infra/aws_pg/jobs/_stagediff_shared.py` (`boot`, `Timer`, `bank_records`, `tracked_hashes`) | REUSED | banking |

Figures: F1 recovery per arm per hop (B3 and B1 panels; ceiling, structured null and calibration drawn
as lines; intervals); F2 position-0 state norm and relative shift per layer, parent vs child, per hop;
F3 Direction 2: first-content-token relative shift per hop and position. Registry rows in
`results/verdict/registry.json`.

## 11. Prediction grid (filled once, at the verdict)

| id | prediction | readout | outcome | artifact |
|---|---|---|---|---|
| P1 | R(bos_parent) H5′ > H5 | B3 (B1 beside) | | |
| P2 | position-0 relative shift H4 < H5 < H5′ | job diagnostics | | |
| P3 (disclosed) | first-content-token relative shift H4 < H5 < H5′ | banks | | |
| P4 | R(bos_parent) at H4 < 0.25 | B3 | | |
| P5 | G1 passes; R(bos_random) < −0.5 at every hop | B3 | | |
| H_sink H5′ | label per §6 | B3 | | |
| H_sink H5 | label per §6 | B3 | | |
| H_pos1 H5′ / H5 | label per §6 | B3 | | |
| H_prior H5′ / H5 | label per §6 | B3 | | |
| G4 ceiling H5′ / H5 / H4 | R(all_parent) ≥ 0.5 | B3 | | |

## 12. Compute budget

| cell | forwards | estimate |
|---|---|---|
| sink-H5p | B1: 255 × (1 parent + 11 child) short; B3: 59 × (1 + 11) at 2048 tokens; diagnostics | ≈ 15 min GPU + 5 min sync/load; `--budget-min 45` |
| sink-H5 | same | same |
| sink-H4 | same | same |
| total | | ≈ 1.0–1.25 instance-hours on g6e.2xlarge (L40S); fallback types as in the w6 list |

## 13. Literature record

Queries (2026-09-06): "attention sink activation patching restore first token residual fine-tuned model
recover capability"; "massive activations BOS token fine-tuning shift causal patching language capability
vision-language model"; "Choi Kim Sink Strength attention sink vision-language adaptation text capability
loss 2026". Read:

- **Choi & Kim 2609.00746** (html, §3.1–3.2, §4.3, §5). Six pairs (Qwen3-VL/Qwen3-8B, InternVL3.5/Qwen3-8B,
  Qwen2.5-VL/Qwen2.5-7B-Instruct, InternVL3/Qwen2.5-7B-Instruct, LLaVA-OV/Qwen2-7B-Instruct, Molmo2-O/
  Olmo-3-7B-Instruct as a separately analysed control). Sink Strength S = median over the last ≈10 layers,
  heads and queries of log[a_sink/(1 − a_sink)], computed on the base LLM; Spearman ρ = 0.97 with the
  IFEval gap; IFEval losses −1.8 to −18.7 points. Repairs tried and failed: post-pretraining QK-RMSNorm
  injection ("scoring only 11 on IFEval at the first evaluated checkpoint against the 59.9 base");
  weight-space merging ("seven off-the-shelf merging settings … fail to recover IFEval on the low-SS
  side"). Head-selective protection is proposed, not run. **No inference-time patching of the sink state
  was attempted** — the gap this study fills. Consistent-with, not predicted-by, for our lineage: their
  Molmo2-O is a different backbone.
- **Sun et al. 2402.17762** (html, §2.2, §3, §4.1, Table 3, App. A.2). Massive activations "appear at: 1. the
  starting word token, 2. the token representing the first period (.) or newline token (\n)"; their values
  are input-agnostic and "functioning similarly to bias terms"; setting them to zero gives infinite
  perplexity, to their means leaves perplexity unchanged (Table 3); attention concentrates on those tokens
  (§4.1); they persist after instruction fine-tuning with "values and positions remaining largely the
  same" (App. A.2). Predicted-by for P5; the first-content-token subset in §0 is their second location.
- **Chen, Lin, Yao 2603.17771** (abstract): attention sinks induce gradient sinks; massive activations act as
  RMSNorm-mediated regulators of that localised gradient pressure; V-scale suppresses the massive
  activations while keeping the sinks. Background for the successor question (which weights move the
  sink), not used in a rule here.
- The Molmo2 / MolmoAct2 papers and the STAGEDIFF record (SEFE, DiMaS, Jain et al.) are cited in the
  parent documents; nothing in them reports an inference-time position-0 transplant.

## 14. Pre-mortem and pre-specified responses

1. **G1 fails** (identity arm changes logits): a hook writes at the wrong index or the tuple output is not
   the residual. Response: cell VOID, fix in code, new attempt; the dry-run is extended with the failing
   case.
2. **OOM on a 24 GB fallback type**: response: relaunch on `g6e.2xlarge,g6e.4xlarge,g6e.xlarge` only, wait
   for capacity; no CPU offload of the parent (it would change the forward).
3. **G4 fails** (all-position band patch recovers < 0.5): the child's upper layers or head carry the loss.
   Response: magnitudes VOID, controls and ordering still read; the successor is the STAGEDIFF head
   transplant combined with the all-position patch — not run here.
4. **G3 fails** (position-0 state prompt-dependent): response: read H_sink from `bos_parent_unrelated`;
   report the dependence.
5. **Every arm recovers about the same** (R's within 0.1 of each other, all above 0.5): the band patch
   is not selective at all — a sign the child's loss is created below layer 12 or in the readout path.
   Response: report H_content / H_downstream; the dose arm `bos_parent_alllayers` is read.
6. **Capacity dry for an hour**: response: the w6 eight-type fallback list; budgets sized for L4.
7. **The job stalls after load** (the w6 pattern): response: `pg kill <id> --force`, new attempt on g6e types.

## 15. Amendment log (dated)

1. 2026-09-06 — spec drafted; the correction of record in §0 written before any new measurement.
2. 2026-09-06 (before the tag) — G0 tolerance set to two items with the per-item disagreement list, after the dry-run and before any launch (batch-1 vs batched bf16 numerics).
3. 2026-09-07 04:48Z (verdict, no rule changed) — G3 failed at H5 (the LIBERO child's position-0 state differs by 1.18 % between
   prompts at layers 6–19); the pre-specified response (§6 G3, §14.4) was applied: H_sink at H5 read from `bos_parent_unrelated`,
   `bos_parent` printed beside it (same label, same R to 0.001). G4 failed at H5′ (0.43) and H4 (0.23): magnitude clauses VOID
   there, controls and ordering read as written. P1 is moot by its own rule (both hops REFUTED).
4. 2026-09-07 04:55Z — verdict re-run once for a figure fix (F1 y-range; the destructive null annotated off scale); `verdict.json`
   identical apart from the timestamp (asserted). Renderer: difference intervals formatted from {point, lo, hi}.
5. 2026-09-07 — for the next author: (a) the G4 ceiling should be read before choosing the patch layer set — at H5′ and H4 more
   than half the loss sits outside the band's residual, so a layer sweep (0–11, 32–35, head) is the decisive next map; (b) the
   G3 threshold 0.01 is at the bf16 rounding scale of an 11 000-norm state; state it in ulps next time; (c) B1's lost margin at
   H4 has lower CI exactly 0.000 → R is N/A there by the `boot_recovery` rule, as designed.
6. 2026-09-07 05:00Z (CK-6 FLAG, wording; no number changed) — tie-break rule stated: strict `correct` is torch argmax over the
   shared prefix, i.e. the lowest index among equal maxima (the STAGEDIFF B1-beh rule). 33 of 10 710 B1 records carry an exact
   fp32 tie between the argmax and the first top-k entry (bf16 logits); in two of them (sink-H5p, discovery item parens-sub-div,
   arms pos1_parent and bos_pos1_parent) the target is inside the tie and counts as wrong. No confirmation record is affected.
   Next run: bank the tie multiplicity beside `top_id`.

