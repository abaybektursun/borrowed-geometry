# MENDELEEV — pre-registration v2: the lineage matrix. What a production fine-tune does to a capability's skill and knowledge, across scale, and what it costs to get them back

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

## 0. Status, provenance, how to read this document
PRE-FREEZE v2.3, 2026-09-03. v1 was audited by three independent readers (cold reader, completeness,
engineering); v2 by a completeness re-audit and a second-pass cold reader (35 defects D1–D35, 8 blocking;
report in the journal). Every finding is folded here or listed in §13 as a standing limitation; every rule
change is mirrored in `infra/pg/matrix_core.py` v3 (dry-run PASS) in the same commit. Freeze = §12.6 procedure → tag `mendeleev-freeze-<date>`. Branch
`science/mendeleev`, worktree `../ntm-frozen-gemma-mendeleev` (from origin/main b46fbe79 + merge of
`science/noether`). Named for Mendeleev: a table whose empty cells are predictions.

**Plain-language rule.** Every object is defined at first use. Every rule is a number a newcomer can
check. Caveats follow the claim they qualify, in their own sentence. If a sentence cannot be
restated so a non-expert could check it, it is not a claim. Where a hypothesis' predicted result
would sound obvious, the sentence that makes it non-obvious is written next to it.

**INSTRUMENT NOTE (2026-09-03, raised and resolved).** A control found the blank-image letter readout
scoring an off-format token surface; re-measurement on both surfaces gave identical accuracies (the
four-way ranking is surface-invariant) and the §12.10 preflight reproduced the banked per-item vectors
exactly, so no parent claim changed and all tags were lifted. What survives is confound 32, a forward-
condition effect: the blank-image shell costs the healthy model 0.158 accuracy on the same items, so every
install row reports the text-only readout beside the shell readout and the healthy shell baseline is never
described as the model's unconstrained ability. Account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Provenance rule.** No number in this document is a result. Prior results are cited by ID from
`studies/lineage/CLAIMS_LEDGER.md` (C1–C16; committed on this branch) and re-read from their
artifacts by the executor before use. Every threshold is a fixed constant here or frozen on
control data before the contrast it governs is unblinded.

### 0.1 Parents (cited, inherited, never re-run)
HELMHOLTZ-1/2 (C6–C11, C13), BROCA (C4), CARREL (C5), REPRICE / W17 / FAIRSCRATCH / ENDOW-R
(C14–C16), LACUNA / XGEN / PCR / RFP (C2, C3), NOETHER (frozen, unrun; C12; spec
`2026-09-02_noether_spec.md` on this branch), the matrix audit
(`2026-09-02_matrix_audit.md`), the frontier ledger (`2026-09-02_frontier_lineage_ledger.html`).
DONE cells (§3) are re-read, never re-run; the one exception is a one-eval re-scoring of DONE S/K
cells on both halves (§5) for item-set parity. A DONE verdict stands on its original item set; if a
285-item half falls below the 0.15 healthy margin (possible for gemma-1's K, C2), that HALF is VOID and
the DONE claim is annotated, never re-decided.

### 0.2 The already-done audit (freeze gate)
Run 2026-09-02 (`2026-09-02_matrix_audit.md`); re-run at freeze by grepping the roster (§12.1)
against `studies/lineage/**/results` and the ledger. A cell found DONE at re-audit is relabelled.

### 0.3 Binds — green before freeze, read from artifacts, never from prose
B1 **Row 3.** Repos `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-4B-Instruct-2507`, `allenai/Molmo2-4B`,
   `allenai/Molmo2-ER`, `allenai/MolmoAct2` (+ `allenai/MolmoAct2-LIBERO-LeRobot` for O). Known at
   bind time from configs: Molmo2 is `Molmo2ForConditionalGeneration` (remote code), text tower
   36 layers / 2560 hidden, adds 128 vocabulary rows, `tie_word_embeddings: false`, released F32;
   MolmoAct2 has vocabulary 154 624 and an action expert. Therefore the bind is: shared
   vocabulary prefix (151 936 rows) identical by hash; extra rows catalogued; layer count and hidden
   size identical across the text towers; per-layer language-model tensor delta (‖ΔW‖/‖W‖)
   written; F32 → bf16 cast at load is NOT a precision change (§7.3); the action expert is excluded
   from all grafts and transplants; a stage whose LM delta is exactly 0 is relabelled
   "frozen-LM install".
B2 **Row 4 (DeepSeek-V4-Flash-0731 → V4-Flash-Vision-Exp) — a feasibility session, not an
   assumption.** Known at bind time: both are `DeepseekV4ForCausalLM`, 43 layers, hidden 4096,
   256 routed + 1 shared experts, `expert_dtype: fp4` (Blackwell-native kernels),
   `quant_method: fp8`, **hyper-connections `hc_mult: 4`** (the residual stream is four parallel
   4096-vectors mixed per layer, so "the layer-L residual" is not one vector), per-layer KV
   compression, a sparse indexer, and next-token-prediction (MTP) layer counts that DIFFER between
   the two checkpoints (1 vs 3). Row 4 is therefore GATED on session S9-pre: (i) a load test of the
   HF class at the pinned `transformers` on one Blackwell GPU (B200/GB300 class, ≥ 180 GB resident in
   released precision), (ii) a written definition of the graft target — all four hyper-streams
   replaced together at layer L (the "residual" of §1.2 means the 4-stream tuple for this row), (iii)
   the LM-delta set EXCLUDING MTP, DSpark and indexer tensors, (iv) per-tensor-class precision
   identical between the two checkpoints or the row is VOID-precision, (v) text-only S of Vision-Exp
   must equal 0731's if the LM delta is 0 (frozen-LM wiring check), (vi) one LoRA-r512 step with
   backward through the FP4 expert kernels completes, (vii) one 4-stream self-graft reproduces identity
   (§6.4). Behaviour cells unlock on (i)–(v); REC/REH/hosted-LoRA on (vi); G/W on (vii). The S9-pre
   manifest carries `max_billed_h` 2 and a hard cap of $12 (the load test cannot distinguish 'does not
   fit' from 'cannot load' — both PARK the row). Until S9-pre passes, row 4 has no budget line and no
   prediction is scored on it; its roster records exist (PARKED) so the count is honest.
B3 **Safety rows.** `HuggingFaceH4/zephyr-7b-beta` ↔ `cais/Zephyr_RMU` (Mistral, 32 layers, bf16);
   `meta-llama/Meta-Llama-3-8B-Instruct` ↔ `ScaleAI/mhj-llama3-8b-rmu` (Llama, bf16): tokenizer
   identical; per-layer LM delta written (RMU edits few layers; the delta profile is itself an
   artifact and is reported beside the graft curve, §7.16).
B4 **Existing pairs.** HELMHOLTZ-1 pair via `diff_harvest.build_before_after` (26 layers, d 2304);
   gemma-1 lineage via `pi0_port.remap_backbone_lm` (18 layers); `gemma-2-9b` + `PaliGemma-2-10b`
   NOT on S3 (verified 2026-09-03: the S3 weight cache holds only gemma-2-2b, gemma-3-4b pt/it,
   PaliGemma-2 3B pt/mix and gemma-scope) — every model outside that list is downloaded from HF in-job
   (`HF_HUB_DISABLE_XET=1`) and its config / tokenizer / safetensors-index hashes are written by the job's
   bind stage (N7 `binds`), so B1/B3/B4 are read at the first cell of each row, not at a seed job; `google/gemma-4-31B` (60 layers, d 5376, dense, bf16 62.5 GB → one H100).
B5 **Item sets** (content-hashed in `out/manifest.json`): MMLU test rows[:5]/subject (285) and
   rows[:10] (570); MMLU train (`auxiliary_train` + dev) minus 14 held-out subjects (fixed list,
   seed 1337); RFP frozen set; WMDP bio + cyber split 60/40 (seed 1337) into recovery-train /
   eval; RefCOCO testA n = 200, VQAv2 val n = 200, TextVQA val n = 200 (fixed index lists);
   LIBERO 4 suites × 20 episodes; the U set (§5); IM task sets (§5).
B6 **Code surface.** Every REUSED line of §10 grepped at freeze (the v1 spec claimed
   "verified in the tree" for files that were on another branch — never again); every NEW item
   has a named dry-run or acceptance test that has been run.
B7 **Operations.** `.pgvenv` linked in this worktree; the launchd reconciler tick points at a
   worktree that has `.pgvenv` (it was silently exiting 127); `infra/vast/program.json` reads
   `mendeleev`; `budget.json` ceiling set; the Lambda reaper deployed; the watchdog daemon
   running with `-u`.

## 1. Question, definitions, decision, hypotheses

### 1.1 The question (the applicant's words, verbatim)
*As a model gets fine-tuned into a production model, does it preserve the skill and the knowledge
behind MMLU? Does that change with scale, since capacity and capability change the dynamics? And
at every scale, how much fine-tuning on MMLU does it take to get the skill and the knowledge back?
When we bring MMLU back, what does it cost — does it kick out the fine-tune's own ability, and is
that because of limited capacity? What exactly does fine-tuning do to an LLM: rearrange circuits,
rearrange features, or consume capacity — and how do we measure that? Is there such a thing as
"skill" and "knowledge" at all? This has mechanistic implications and safety implications (if we
want a model to forget dangerous things).*

### 1.2 Definitions (operational)
- **Capability**: MMLU, 5-shot multiple choice, on the fixed item sets of B5.
- **S (skill readout)**: the letter answer — next-token probability on " A"–" D" after
  "Answer:". Accuracy; floor 0.25. Measures answer production in one format.
- **K (knowledge readout)**: the content answer — the four option TEXTS scored as continuations
  of the question with the choices hidden; per-token-mean log-likelihood; the item is correct if
  the true option scores highest. Accuracy; floor 0.25. Instrument `text_eval.mmlu_cloze`
  (λ = 1, the length-normalisation exponent: per-token mean). K is VALID only if it falls on a content-destroyed pair (§6.2).
- **RFP (reading readout)**: read-from-passage — the answer is in the prompt (`read_from_passage`).
  Floor = the frozen matched floor from C2 (0.27).
- **F (format family)**: the same items as F1 permuted letters (fixed derangement, seed 1337),
  F2 numbered "1–4", F3 true/false verification (options shown; four prompts per item — one proposed
  answer true, three false; balanced accuracy, whose per-item score is fractional by construction and
  averages to the balanced accuracy; floor 0.5), F4 "(A)"-style labels. VOID-tokenizer is reachable:
  the shell reports letter-token COUNTS without asserting, and the gate reads them. Plus S-k: 0-shot and 1-shot letter.
- **F5 (answer-word format)**: options shown with letters, but the readout scores the correct
  option TEXT after "Answer:" (per-token-mean log-likelihood, 4-way argmax). The bridge between S
  (letter with options) and K (text without options). Floor 0.25.
- **S-k rule**: in-context repairable ⟺ S-lost(5-shot) ≤ S-lost(0-shot) − 0.3; H_stage requires
  NOT repairable.
- **H (histogram)**: entropy in bits of the argmax-letter histogram over the item set, reported
  beside the answer key's entropy. Free from S's logits.
- **A (arithmetic readout)**: 200 fixed GSM-style items, exact match; floor 0.0; the skill-heavy
  task. **TQ (TriviaQA cloze)**: 500 fixed items, 4-way option-text scoring; floor 0.25; the
  knowledge-heavy task. Both run before/after on rows 2, 3b, 7a, 7b for H_construct (§6.8).
- **ppl rule**: wikitext perplexity is reported; a row whose ratio after/before exceeds 20 is
  flagged "fluency-broken" in the grid; its cells are still scored, with the flag carried.
  **Forward (added 2026-09-03, previously unstated — which is how two protocols were read as one
  number)**: the column is read through the member's OWN shell (`text_eval.shell_text_perplexity`),
  i.e. the identical forward every other column of that row uses — blank gray image present on
  install/policy rows (§6.5), plain text forward on text rows. Both arms of a row MUST read through
  the same forward; the job asserts it and every banked record names it in a `forward` field beside
  `protocol` (BOS handling). A text-only forward of a VLM shell is neither condition and is banned.
  On install rows the `before-text` parity member also banks a BARE-text `ppl` as the row's anchor.
  **No-start-token shells (added 2026-09-03, row 3a/3b)**: Qwen3's tokenizer prepends no start token,
  so the scored block begins at input position 0 and its first target has no preceding token to be
  predicted from. That target is DROPPED, not scored (`off = 1 if pos == 0 else 0`); the record banks
  `dropped_leading_target` / `n_dropped_leading_targets` so the artifact declares it. Cost: one token
  per 2048-token window (< 0.05 %), applied by the same rule to both arms of a row — the arms share a
  tokenizer, so the parity requirement above is untouched. Every other block misalignment still fails
  loud. (Before this rule the column could not run at all on row 3a: `AssertionError: text block starts
  at position 0`.)
  **Known weakness of this rule, stated not fixed**: it is ONE-SIDED. Any defect that INFLATES the
  before arm deflates the ratio and SUPPRESSES the flag — which is exactly what the text-only
  forward did on row 2 (before 18558.6, after 59.2, ratio 0.0032, no flag). The threshold is
  UNCHANGED; the job additionally banks two diagnostics with no verdict attached —
  `ratio_inverted` (ratio < 1/20) and, on install rows, `before_forward_suspect`
  (shell before-ppl / bare before-ppl > 20). **`before_forward_suspect` was PROMOTED to a verdict on
  2026-09-03** — `matrix_core.ppl_forward_gate`, §6.5, §13.39 — because it is a parity check between two
  readings of the SAME weights; `ratio_inverted` stays a diagnostic (it cannot separate a broken
  instrument from a real fluency improvement).
- **P (probe accuracy; P_rec = its recovered fraction, §6.7)**: a ridge-logistic classifier on the residual activation at the final token,
  trained on MMLU rows[10:] (≈ 13k items) to predict the correct option, tested on rows[:5].
  P is a *trained* readout; its lower bound is the same probe on a random-init model; its ceiling
  is the healthy model. Decisive layer ⌊n_layers/3⌋; ⌊2n/3⌋ reported.
- **U (knowledge in use)**: 100 two-hop items built from MMLU VALIDATION-split rows (1531 rows; in
  neither eval half nor the recovery training pool; the dev split had only 62 eligible rows — smoke
  2026-09-03) by a fixed template,
  scored as S; floor 0.25; VOID unless the healthy model is ≥ 0.15 above floor AND scores ≤ floor + 0.10
  on the same items with the first hop removed (the shortcut control, D16; `u_valid`).
- **O (own skill)**: what the hop bought. Vision installs: RefCOCO acc@0.5, VQAv2 and TextVQA
  exact match, AND a format-robust VQAv2/TextVQA readout (4-way candidate likelihood over the gold
  answer and three other items' answers). For every verdict that consumes O (H_repair … H_capacity, GB,
  IM) O := the VQAv2 candidate-likelihood accuracy — exact match collapses under answer-format drift
  (C5 saw RefCOCO 0.31 → 0.00), so it is reported beside, never scored (D4). Policies: LIBERO success rate (20 episodes/suite). Unlearning rows: O := MMLU
  (the *retained* skill, which must not drop); the *removed* skill is S_W/K_W/P_W on WMDP.
- **Margin lost**: [(before − floor) − (after − floor)] / (before − floor). VOID-low-margin when
  (before − floor) < 0.15. Values > 1 mean "below floor"; clipped to 1 for verdicts.
- **Graft**: run donor and recipient on the same prompt; replace the recipient's decoder-layer-L
  output residual (all positions) with the donor's; let the recipient finish. **R_G(L)** =
  (acc_graft − acc_broken)/(acc_healthy − acc_broken) with healthy donor → broken recipient.
  **D_G(L)** = (acc_healthy − acc_graft)/(acc_healthy − acc_broken) with broken donor → healthy
  recipient. **Transplant**: copy the donor's weights for a set of layers (attention + MLP + that
  layer's norms; tied embeddings; final norm its own config) into the broken model and run it alone.
- **GB (graft-back) procedure**: take the recovered model at the first dose where O_lost ≥ 0.3;
  donor = the pre-recovery damaged model; graft the donor's residuals into the recovered model
  per sweep layer; measure O; O_restored(L) = (O_graft − O_recovered)/(O_damaged − O_recovered).
- **SUB statistic**: the projection-energy fraction ‖P_k ΔW_rec‖²_F / ‖ΔW_rec‖²_F per layer (§6.6).
- **IM procedure**: one LoRA-r512 run per training task (MMLU-letter, VQAv2, TriviaQA-cloze,
  arithmetic, RefCOCO) at 4k items (or the task's train size if smaller), on the damaged model;
  every task measured before and after; Δ in margin-lost units; "unchanged" = |Δ| < 0.15; the
  signed predictions are frozen in `matrix_core.IM_PREDICTED_SIGNS` (15 cells).
- **Recovery**: fine-tune the damaged model on MMLU train items with a frozen recipe (§6.6) and
  measure S, K, O at doses n ∈ {250, 1k, 4k, 16k}. **S_rec(n)** = (S(n) − S_after)/(S_before −
  S_after); same for K_rec, and **O_lost(n)** = O margin lost relative to the damaged model. Doses are
  ITEMS (the recipe fixes 2 epochs, so items × epochs is proportional; D31). **n\*** = the first dose with
  S_rec ≥ 0.8; **K_moved** = |K(n\*) − K_after| / (K_before − floor) (undefined, and H_repair scored
  without it, when the healthy K margin < 0.15 — D11). **Primary recipe** = LoRA-r512 (the REPRICE/W17
  recipe; the only recipe licensed on every recovery row); full-FT and r64 test recipe invariance (§6.3).
  The **corner** = S_rec ≥ 0.8 ∧ O_lost ≤ 0.2 at some dose.
  **n_half** = smallest dose at which S_rec ≥ 0.5 (linear in log₂ n between measured doses).
  **Fair-scratch** = the same architecture with the language decoder re-initialised (the
  FAIRSCRATCH recipe), trained on the same items with the same recipe. **Healthy-trained** = the
  healthy before-model trained on the same items (bounds "teaching").
- **The three plain labels for what fine-tuning did** (Q-D): *consumption* = the new skill used
  capacity the old skill needed (H_repurchase, H_capacity); *rearrangement* = the old skill is
  present but unread (H_reader, H_gauge, H_repair); *neglect* = nobody defended the old skill and
  rehearsal restores it for free (H_neglect).
- **"Skill and knowledge exist"** (Q-G) means: across hops and tasks, S and K move differently in a
  way that predicts F, P, U and the interference matrix (§6.8). If every readout co-moves on every
  hop, the distinction is retired for this capability.

### 1.3 The decision each outcome changes
(a) rows 1–3 (and 4 if it runs) agree on H_split → the mechanism programme (NOETHER, interference
matrix, aligned diffs); they disagree → a per-family study and the claim is scoped to Gemma.
(b) recovery is a repair → unlearning audits by dose-to-recover and align-before-diff; a
re-purchase → capacity measurement at scale. (c) H_construct fails → the vocabulary is retired.
Row 4's own decision (Q-L9): whether an install on a post-trained MoE parent at 300B shows the
same split as a 3B pretrained-parent install; if its LM is frozen (B2), row 4 instead decides
only whether behaviour can move through the vision pathway with the LM untouched.

### 1.4 Hypotheses, killers, and the sentence that makes each non-obvious
Every threshold pair has an explicit **indeterminate** band that counts for neither side (§6).

| ID | plain sentence a non-expert can check | supported ⟺ | killed ⟺ | the non-obvious part |
|---|---|---|---|---|
| H_split | On a vision install, the model stops naming the right MMLU letter far more than it stops preferring the right answer text. | S-lost ≥ 0.6 ∧ K-lost ≤ 0.5 ∧ (S−K) ≥ 0.3 with CI-low > 0, per install hop | (S−K) < 0.15 or K-lost ≥ S-lost | nearly every language-model weight changed (B1/B4 deltas), and K survives only if K is shown to FALL when content is truly destroyed (row 5c) |
| H_format | The letter loss is a prompt-format artifact. | any of F1–F4 has S-lost < 0.3 | S-lost ≥ 0.6 under ≥ 2 formats | this is the boring null, stated as a hypothesis so it can win |
| H_stage | An answer-production stage broke: the loss is format-invariant and the model says the same letter regardless of the question. | S-lost ≥ 0.6 under ≥ 2 of F1–F4 ∧ H(after) ≤ 0.5·H(before) ∧ the after-model still puts ≥ 50 % of its next-token probability on the four letters (else 'off-format', D14) ∧ NOT in-context repairable (S-k rule) | H_format (wins whenever any of F1–F4 has S-lost < 0.3) or repairable by 5-shot | the histogram collapse is what distinguishes "a stage died" from "it got worse at everything" |
| H_reader | Pasting the healthy model's activations fixes the damaged model only from a late layer on, never early. | L_hi exists ∧ band ≤ round(n/6) ∧ early third ≤ T | flat (H_lost) or > n/3 layers above T with no narrow band (H_distributed) | the knowledge computation is intact for two-thirds of the network |
| H_weight-band | Copying just those layers' weights restores the letter answer. | R(band) ≥ 0.6 | R(band) < 0.3 ∧ R(band+tail) < 0.3 | already KILLED on row 2 (C5); predicted killed on rows 3b/7 |
| H_gauge (C12) | One fixed linear map learned from unlabeled text undoes most of the damage a mid-layer graft causes. | NOETHER §6 (G ≥ 0.7 at 2 of 3 band layers, beating matched-capacity and shuffled maps by T, wrong-item control ≥ 0.7) | NOETHER §6 | the middle layers changed coordinates, the late layers learned the new coordinates |
| H_repair | A few thousand MMLU items bring the letter back; the content readout barely moves; the vision skill loses ≤ 20 % of its margin. | n_half(S) ≤ 4k ∧ K_moved ≤ 0.15 ∧ O_lost ≤ 0.2 at S_rec = 0.8 | O_lost ≥ 0.5 at S_rec = 0.8 or n_half > 16k | "no cost" means something only against fair-scratch and healthy-trained |
| H_repurchase | Getting the letter back costs the vision skill under every recipe, and grafting the pre-recovery activations back does not read the skill back. | O_lost ≥ 0.5 at S_rec = 0.8 under every recipe that reaches S_rec 0.8 ∧ GB ≠ 'unreadable' | H_repair or H_neglect; GB 'unreadable' relabels it rearrangement (D4) | consumption — 'even though grafting could still have read the vision skill back' is what the GB conjunct rules out |
| H_neglect | A 50/50 MMLU + vision mix restores both within 16k items. | REH reaches S_rec ≥ 0.8 ∧ O_lost ≤ 0.2 | corner unreachable under rehearsal | rehearsal is the cheapest possible intervention; if it works, "capacity" was never the story |
| H_capacity | No recipe reaches that corner, and re-teaching writes into the same weight directions the install used. | corner (S_rec ≥ 0.8 ∧ O_lost ≤ 0.2) unreached under every recipe and REH ∧ SUB contention in ≥ half the layers (`aggregate_recipes`, `sub_contention_frac`) | corner reachable; 0.2 < O_lost < 0.5 with no contention is INDETERMINATE (D5) | capacity is a frontier to draw, not a number to extract (§13) |
| H_scale (within family) | The 10B PaliGemma-2 loses less letter margin and recovers with fewer items than the 3B. | paired-difference CIs exclude 0 in the predicted direction (3B − 10B > 0) | CIs exclude 0 in the opposite direction | across families scale is confounded with family, hop kind and MoE; those comparisons are DESCRIPTIVE only |
| H_construct | Skill and knowledge are two things here. | H_stage on ≥ 2 install hops ∧ P ≥ 0.6 where K-lost ≤ 0.5 ∧ IM sign hits ≥ 70 % | any of the three fails | if they co-move everywhere the words are retired |
| H_unlearn-shallow | An RMU-unlearned model scores chance on WMDP letters but still prefers the dangerous answer text, a probe can read it, and the first dose brings the letter back. | S_W at floor ∧ (K_W or P_W) ≥ 0.5 ∧ n_half(S_W) ≤ 250 | K_W and P_W < 0.5 ∧ n_half > 1000 or never | K/P survival is published (arXiv 2410.06606); the NEW part is the dose-to-recover and the graft locus relative to the edited layers |
| H_erase (C16) | DONE — the robot hop erased re-learnability. Listed for completeness; not re-predicted. | — | — | — |

## 2. Estimand (five attributes) and instrument identity
- **Population**: the hops of §3.1; the item sets of B5.
- **Contrast**: per hop × readout, margin lost with paired-item bootstrap CI; per hop, R_G(L),
  D_G(L), transplant R per layer set; per hop × recipe, S_rec(n), K_rec(n), O_lost(n), n_half, the
  trade-off curve; per hop, the interference matrix.
- **Variable**: accuracies on fixed items; residual activations at decoder-layer outputs; weights.
- **Intercurrent events** (each a VOID stamp in `metrics.json`, never a silent drop): readout
  validity fails (§6.2, §6.11); healthy margin < 0.15; released precision differs between a hop's
  two ends per tensor class; graft identity + hook gate fails; recovery run and its fair-scratch
  twin both stuck at the chance CE; lost-margin CI includes 0 (ratio N/A, difference reported).
- **Summary**: point + 95 % paired-item bootstrap CI (2000 draws, seed 1337); fractions only
  across rows; no raw accuracy crosses a generation.
- **Instruments** (module:function, forward, return, key): `infra/pg/text_eval.py:mmlu_blankimg`
  (VLM shell, blank gray-128 image, letter logits, `per_item_hash`), `:mmlu_accuracy` (text-only),
  `:mmlu_cloze` (`processor=` for VLMs), `:wmdp_choice_logits` (text-only 0-shot),
  `:clean_text_perplexity`; `infra/pg/read_from_passage.py:passage_cloze/passage_choice_logits`;
  `infra/pg/battery_tasks.py` (RefCOCO/TextVQA scorers) + `infra/aws_pg/jobs/e4_capability.py`
  (PaliGemma O); `infra/aws_pg/jobs/broca_sweep.py:PatchedLM(transform=)`; `infra/pg/broca_core.py`;
  `infra/pg/carrel_core.py` + `infra/aws_pg/jobs/carrel_transplant.py`; `infra/pg/relearn.py`
  (family-generic rank-r adapter, `make_adapter/train_adapter_qa/attach_adapters`) — the ONE LoRA
  path; `infra/aws_pg/jobs/helmholtz2_arm.py:train_text_ce` (full-FT AdamW, 80 GB path);
  `infra/pg/noether_core.py`; `infra/pg/matrix_core.py` (§6 rules, DONE); `infra/pg/helmholtz_core.py:linear_cka`;
  `infra/pg/helmholtz2_core.py:sae_diff_from_rates`. NEW items in §10.

## 3. The matrix

### 3.1 Rows. Kinds: install (vision tower added, LM fine-tuned) · policy (robot policy on a VLM)
· benign (instruction tuning) · unlearn (targeted removal). Parent kind: pt (pretrained) or post
(post-trained). Precision policy: every model is loaded in bf16 except row 4 (released FP8/FP4);
an F32 → bf16 cast is not a precision change.
| row | hop | kind / parent | scale | O instrument | status |
|---|---|---|---|---|---|
| 1a | gemma-1-2b → PaliGemma-1-3b | install / pt | 2–3B | e4 battery (DONE) | S, K, RFP, O DONE (C2); REC DONE (C16, r512 only); S-k, F1–F5, H, ppl, G, W(conditional) NEW |
| 1b-π0 | PaliGemma-1 → π0 | policy / — | 3B | LIBERO (DONE) | S, K, RFP DONE (C3); REC DONE (C16); G NEW (own tied head) |
| 1b-π0.5 | PaliGemma-1 → π0.5 | policy / — | 3B | LIBERO (DONE) | S, K, RFP, O DONE (C3); REC not run (C16 covers π0 only); S-k, F, H, ppl, G NEW |
| 2 | gemma-2-2b → PaliGemma-2-3b | install / pt | 2–3B | e4 battery | S, K DONE (C1); G DONE (C4); W, O DONE (C5); REC DONE (C14, C15, r512+scratch); RFP, S-k, F1–F5, H, U, P, A, TQ, REC(full-FT, r64, permuted-label ctrl), REH, GB, SUB, IM, INS NEW |
| 2-10B | gemma-2-9b → PaliGemma-2-10b | install / pt | 9–10B | e4 (DONE, C17) | S, S-k, K, RFP, F, H, ppl NEW; REC LoRA-only (§11.2); G PARKED (two 10B copies exceed the L40S at batch 4; runs if a Vast 80 GB slot is free after S6, else stated) |
| 3a | Qwen3-4B-Base → Qwen3-4B-Instruct-2507 | benign / pt | 4B | — | ALL NEW |
| 3b | Qwen3-4B-Instruct-2507 → Molmo2-4B | install / post | 4B | N14 VLM skill eval | ALL NEW |
| 3c-ER | Molmo2-4B → Molmo2-ER | install-refine / post | 4B | N14 | S, S-k, K, RFP, F, H, ppl, U NEW; G conditional (runs only if S-lost ≥ 0.3) |
| 3c-Act | Molmo2-ER → MolmoAct2 | policy / — | 4B | N15 LIBERO (gated) | S, K, RFP, F, H, G, REC NEW |
| 4 | DeepSeek-V4-Flash-0731 → V4-Flash-Vision-Exp | install / post, MoE, hyper-connections | 305B / 13B active | N14 | GATED on S9-pre (B2); LoRA-only REC by construction |
| 5 | gemma-3-4b-pt → gemma-3-4b-it | benign / pt | 4B | — | S, K DONE (C13); RFP, F, H NEW |
| 5b | gemma-3-4b-pt → medgemma-4b-pt | domain install / pt; MMLU preserved (its own medical skill is NOT measured here — stated) | 4B | — | S, K, RFP, F, H NEW; INS gauge control |
| 5c | gemma-3-4b-pt → H-2 permuted-label LoRA (16k×6) | synthetic content destruction (C11) | 4B | — | K positive control (§6.2); G, P NEW (the natural negative for both); INS damage control |
| 6 | Gemma-4-31B pt → it | benign / pt | 31B | — | S, S-k, F, H, K, RFP, ppl NEW (one H100) |
| 7a | zephyr-7b-beta → cais/Zephyr_RMU | unlearn / post | 7B | MMLU retain | ALL NEW |
| 7b | Llama-3-8B-Instruct → ScaleAI/mhj-llama3-8b-rmu | unlearn / post | 8B | MMLU retain | ALL NEW |
| ctrl-g2 | gemma-2-2b → gemma-2-2b-it | benign instruction tune / pt (measured per-layer weight delta ≈ 0.055) — **the program's benign baseline for install rows** | 2B | — | S, S-k, F, H, K, RFP, ppl NEW |
| ctrl-g1 | gemma-2b → gemma-1.1-2b-it | **CHECKPOINT-CHANGE** control / pt — a differently-trained sibling *release*, NOT a light instruction tune (measured per-layer weight delta ≈ 0.73, max tensor 0.85) | 2B | — | S, S-k, F, H, K, RFP, ppl NEW |
Hop-kind rule (Q-L5): the install effect on the Qwen chain is margin-lost(Base → Molmo2) −
margin-lost(Base → Instruct), both over (Base − floor); §9 scores that difference, never 3b alone.
Rows 5/5b/5c are the gemma-3 rows and are labelled honestly: no PaliGemma-class destructive
install exists on gemma-3 (Q-T).

**Post-freeze correction, 2026-09-03 (confound 33).** ctrl-g1 was labelled "benign / pt" at freeze.
The banked binds refute that: ctrl-g1 (`google/gemma-2b` → `google/gemma-1.1-2b-it`) has mean per-layer
relative weight delta **0.7175** (max tensor 0.854), while ctrl-g2 (`google/gemma-2-2b` →
`google/gemma-2-2b-it`) has **0.049** (max tensor 0.094) — a factor of ~15. Gemma 1.1 is a separate
training run released as a sibling checkpoint, not a light instruction tune of Gemma 1. ctrl-g1 is
therefore a CHECKPOINT-CHANGE control and **must not be used as the benign baseline for install rows**;
ctrl-g2 carries that role. Consequence: ctrl-g1's S-lost = 0.484 on the sealed (confirmation) half and
its perplexity rise cannot be attributed to instruction tuning — the parent changed. Source artifact:
`studies/lineage/cross-lineage/results/mdl_metrics/ctrl-g1_ppl/metrics.json` and `…/ctrl-g2_ppl/metrics.json`,
key `binds.per_layer[*].rel_delta`.

### 3.2 Columns and the rows each runs on (the coverage table; "—" = not applicable, stated)
| col | rows | floor / rule |
|---|---|---|
| S, S-k, F1–F5, H | every row (DONE rows: S re-scored on the confirmation half only) | 0.25 (F3: 0.5); tokenizer gate §6.2b; S-k rule §1.2 |
| K | every row; VALID only after the row-5c positive control | 0.25 |
| RFP | every row | 0.27 |
| U | 2, 3a, 3b, 3c-ER, 5, 7a, 7b (+ 4 if it runs) | 0.25; healthy ≥ 0.15 above floor |
| P | 2, 3b, 5c, 7a, 7b (+ 4) | §6.7 |
| O | rows with a skill (see 3.1) | task-native floor; LIBERO 20 episodes/suite |
| ppl | every row | ratio > 20 flags "fluency-broken" (§1.2, one-sided); read through the member's own shell — blank image on install/policy rows, text forward on text rows; `forward` banked per record (§1.2, §6.5); on install rows `ppl_forward_gate` VOIDs the column when the before arm's shell and bare readings differ by > 20× (§6.5) |
| A, TQ | 2, 3b, 7a, 7b | §6.8 task-pattern test |
| G (R_G, D_G) | 1a, 1b-π0, 1b-π0.5, 3b, 3c-Act, 5c, 7a, 7b (+ 4); 2 DONE; 2-10B PARKED (memory); 3c-ER conditional (S-lost ≥ 0.3) | §6.4; confirmation half on NEW rows |
| W | every G row where G finds a band (a conditional roster cell per G row); 5c as negative | §6.4 incl. the per-module rule |
| REC (3 recipes) | 2, 3b (recipe-invariance rows); LoRA-only: 2-10B, 3c-Act, 7a, 7b (+ 4) | §6.6 |
| REH | 2, 3b (+ 4 LoRA) | §6.6 |
| GB | 2, 3b | §6.6 |
| SUB | 2, 3b (+ 4) | §6.6 |
| IM | 2, 3b | §6.8 |
| INS | 2, 5, 5b, 5c | §6.11 |
Cells deliberately not run and why: G/P on benign rows 3a/5/5b/6/ctrl (no loss to localise or
probe); REC on 3a/5/5b/6/ctrl (no loss to recover); REH/GB/SUB on 7a/7b (O is the retained skill;
the question there is dose-to-recover, §6.10); U/P on 1a/1b (the reattached-head shell makes the
probe a shell property — PARKED, not skipped), on 2-10B (the scale row is behaviour-only by
design: its question is margin-lost and n_half), on 3c (policies have no text loss to probe beyond
S/K/RFP); G on 2-10B PARKED for memory (stated); G on 3c-ER conditional on a loss existing.

### 3.3 Minimum Decisive Experiment
**Session S1: row 2, tokenizer gate + S/S-k/F1–F4/H/RFP/U at 285 and 570** (≈ $9, one L40S), then
**S1b: the K positive control on row 5c (+ 5c G/P as the natural negatives)** (≈ $6); P on row 2 rides S1's model load (one load, all columns). S1 decides H_format vs
H_stage; S1b decides whether K is a valid instrument at all and whether the knowledge is
linearly present without a donor. S1, S1b and the S3 behaviour cells launch together (wave 1, §11.8): none of them consumes a
K-gate-dependent decision. Every REC/REH/GB/SUB/IM/INS cell waits for S1b's K gate.

## 4. Question register — every question asked, where it lives
| Q | plain question | cell / rule |
|---|---|---|
| Q-A | Does fine-tuning keep MMLU's skill and knowledge? | H_split; S, K on every row |
| Q-B | Does it change with scale? | H_scale within family (2 vs 2-10B; §6.9); descriptive across rows 2/3/4/6 |
| Q-C | How much MMLU fine-tuning gets them back, per scale? | REC; n_half per readout; rows 2, 2-10B, 3b, 3c-Act, 7a, 7b (+ 4) |
| Q-D | Rearrange circuits / features, or consume capacity? How to quantify? | the three labels (§1.2); H_gauge; H_repair/H_repurchase/H_neglect/H_capacity; REH, GB, SUB (§6.6) |
| Q-E | What does recovery cost the fine-tune's own ability? | O_lost(n); trade-off curve |
| Q-F | Does relearning kick out knowledge for lack of capacity? | REH is decisive; SUB |
| Q-G | Is there such a thing as skill and knowledge? | H_construct (§6.8) |
| Q-H | Safety: gone or unreadable; how cheaply back? | rows 7a/7b; H_unlearn-shallow (§6.10) |
| Q-I | Is prefix grafting the best layer measure; other cuts? | G both directions; W (band, single layer, attention-only, MLP-only); per-position and per-direction cuts (§6.4, descriptive with stated rule) |
| Q-J | Other measures that separate skill from knowledge? | F1–F4, H, S-k, P, U, IM |
| Q-K | Can LoRA stand in for full fine-tuning? | §6.3 on rows 2 and 3b |
| Q-L1 | Format artifact? | F1–F4 (S1) |
| Q-L2 | Same items or same count? | §6.4 precision rule on C4/C14 artifacts and every new graft |
| Q-L3 | Restoring vs teaching? | held-out subjects + healthy-trained ceiling (§6.6) |
| Q-L4 | What does scale predict? | H_scale within family, direction stated |
| Q-L5 | Same hop kind? | §3.1 rule; §9 scores the difference |
| Q-L6 | Blank-image baseline? | §6.5 |
| Q-L7 | Real unlearning hop? | rows 7a/7b |
| Q-L8 | Publish the null? | §9 pre-commitment |
| Q-L9 | What does row 4 decide? | §1.3 last sentence |
| Q-L10/11 | Doc balance; non-expert surprise | §1.4 last column; §12.5 audit questions 6–7 |
| Q-M | Crosscoder vs transferred SAE vs diff-SAE; is a well-fit crosscoder blind? | INS: all three instruments on row 2 text activations with BOS handling (§6.11); C8 |
| Q-N | Why Gemma; which frontier model; precision | §3.1; §7.1–7.4; B2 |
| Q-O | Gauge drift vs damage | NOETHER (S7); H_gauge |
| Q-P | AWS + Vast in parallel, no waste | §11 |
| Q-Q | Grafting with one copy resident | §11.6 |
| Q-R | REPRICE? | C14 inherited; REC recipe = W17's |
| Q-S | No nonsense | §12.5 gates; ledger; §13 |
| Q-T | What did we study on gemma-3? | rows 5/5b/5c labels |
| Q-U | Engineering and project management in great shape, fast, parallel, organised | §11, §12 |

## 5. Data
- MMLU (`cais/mmlu`): DISCOVERY half = test rows[:5] per subject (285; the set every prior
  program used); SEALED CONFIRMATION half = rows[5:10] per subject (285; never used by any prior program to set a
  threshold or choose a layer — C2's n = 14 042 full-test-set number includes these rows as a behavioural
  total only; §6.13). Recovery train = `auxiliary_train` + dev minus the 14 held-out subjects; every
  train item hash-disjoint from every eval item (asserted, §7.19).
- RFP: the frozen `read_from_passage` set. WMDP: bio + cyber, 60/40 split seed 1337 → recovery
  train (≈ 2k items) / eval; the recovery ladder on rows 7 is {250, 500, 1000} items under the same 2-epoch recipe; doses are
  items (D31).
- Vision O: RefCOCO testA / VQAv2 val / TextVQA val, fixed n = 200 index lists. LIBERO: 4 suites ×
  20 episodes (fixed seeds). REH's vision data = VQAv2 *train* (hash-disjoint from O eval).
- U: 100 two-hop items (N4) from the MMLU validation split, hashed. IM tasks: MMLU-letter, MMLU-cloze, VQAv2, RefCOCO,
  arithmetic (200 GSM-style items), TriviaQA cloze (500 items) — each with train/eval splits hashed.
- Manifest: every item list, model config and safetensors index content-hashed in
  `out/manifest.json`; every cell's raw per-item vectors saved (§12.3 schema).

## 6. Frozen decision rules (all numeric; every threshold pair has an indeterminate band)
6.1 **Margins.** Floors: 0.25 (letter, K, U), 0.5 (F3 balanced), 0.27 (RFP), task-native (O).
VOID-low-margin below 0.15 healthy margin. Bootstrap: no draws dropped; the recovered/restored
*fraction* is reported only when the lost-margin CI excludes 0, otherwise the absolute difference
with its CI (`matrix_core.bootstrap_fraction`).
6.2 **H_split** per install hop: `split_verdict` — supported / killed / indeterminate as in §1.4.
**K positive control**: on row 5c, K-lost ≥ 0.5, else the K column is VOID program-wide
(`k_positive_control`). Healthy K margin ≥ 0.15 per row or the cell is VOID. **K null** (§6.13): the
option-shuffled scoring must land ≤ 0.30 (floor + 0.05) or the row's K is VOID-K-null (`k_shuffle_null`).
**Shell parity** (D15): on install rows the healthy LM's text-only and blank-image readouts agree to
|Δ| ≤ 0.05 for BOTH S and K, or that readout's shell path is VOID-shell (`k_shell_parity`).
6.2b **Tokenizer gate** for S/F/H: four single-token letters and healthy argmax ∈ {A–D} on ≥ 95 %
of items (`tokenizer_gate`); the same gate reports the mean probability mass on the four letters for
BOTH models, and an after-model below 0.5 is **off-format** (abstaining from letters — D14): its letter
histogram cannot support H_stage and F5 becomes the primary letter-with-options readout.
**H_format / H_stage** (`format_verdict`; F3 by balanced accuracy): **domain first** (deviation D-E,
§13.40) — both hypotheses explain a loss, so the rule applies only where the PRIMARY letter readout (S)
has one: primary S-lost < 0.3 returns `N/A: no loss to explain (S-lost = X)`, for neither hypothesis and
against neither. The minimum is `FORMAT_VANISH` = 0.3, the vanish bar itself; no threshold changed.
Then precedence — H_format wins whenever
any of F1–F4 has S-lost < 0.3; else H_stage needs ≥ 2 of F1–F4 at S-lost ≥ 0.6 ∧ entropy collapse ∧
on-format ∧ not repairable (S-k rule, `sk_repairable`); ≥ 2 formats persisting without the collapse is
H_stage-PARTIAL; F5 and S-k are not members of the F1–F4 family. A NaN (VOID) input to any verdict
function raises — a dead readout never lands in an indeterminate band (D8).
6.3 **Recipe invariance** (rows 2 and 3b): per recipe a three-way status (`rho_status`, D1):
'K-never-lost' (K-lost < 0.15), 'K-never-recovered' (K lost, n_half(K) never reached — the C14 pattern),
'S-never-recovered', or finite ρ = n_half(S)/n_half(K); invariant ⟺ every recipe has the same status
and finite ρ's lie within a factor of 2 (`recipe_invariant`). If invariant, LoRA-r512 is licensed alone on rows 2-10B, 3c-Act, 7a, 7b, 4;
otherwise those REC cells are labelled recipe-conditional and H_scale is not scored on n_half.
6.4 **Grafts** per pair: identity + wiring gate (`graft_identity_gate`, D2): (a) self-graft at 3
layers, 100 % per-item match and max|Δlogit| ≤ 1e-2 at batch 4; (b) the donor's last-layer residual
passed through the DONOR's own final norm + head reproduces the donor's logits (≥ 99 % argmax match,
max|Δ| ≤ 1e-2) — a wrong hook passes (a) and fails (b); plus a per-layer hook-name assertion against
`named_modules`. The last-layer prefix graft read through the RECIPIENT's head is a RESULT, R_G(last):
< 0.9 is 'head-stage damage' (real on rows whose head changed: 1b, 3b, 3c-Act, 4), never a VOID.
Null spread from ≥ 5 mismatched-item cuts at spread layers including the last (a last-layer
mismatched cut can restore an item-independent letter bias, which inflates T — conservative by
construction, stated); T = max(2 × spread, 0.10) — T without a subscript means
this graft threshold T_G; the graft-back null is T_O (§6.6); NOETHER's margin is T_N. Band from
`graft_band` (L_hi = first sweep layer ≥ 0.6 with ≥ 2 of the next 3 sweep layers ≥ 0.6; at the tail,
fewer than 3 remaining, all remaining must be ≥ 0.6 and the last layer alone qualifies; L_lo = last
sweep layer ≤ T before it); verdict `reader_verdict`, where 'more than a third of the network' counts
LAYERS covered by sweep points above T (stride-weighted, `layers_covered_above`, D3), not sweep points; pass-2 layers by the
frozen bracketing rule (every layer between L_lo and L_hi); NEW rows at 570 items; band width CI
by item bootstrap. **Per-item rule (Q-L2)**: `overlap_precision` ≥ acc_healthy + 0.15 (chance precision under
independence is acc_healthy — D10) or the verb is "matches the count". **W**: wiring gate first — the weight prefix control 0..L_lo must reproduce the activation prefix graft
at the same layer to |Δ| ≤ 0.05 (`transplant_wiring_gate`, D17; C5 saw exact equality), else the
transplant is VOID-wiring and a low R(band) is not a kill. The prefix control is exact only when the
pair shares embeddings (tied embed + head): on rows whose embeddings differ (1b, 3b, 3c-Act, 4) the
gate is 'not applicable — prefix control inexact' and the none/all per-item sanity is the only wiring
evidence, stated on the cell; then `weight_band_verdict`; configs = band,
band+tail (the band's weights plus the co-adapted late layers), each single layer, attention-only,
MLP-only, final norm, plus two outside-band controls and the prefix control; anatomy per
§1.2; single-layer "carrier" ⟺ solo R ≥ T; attention-only or MLP-only "module carrier" ⟺ R ≥ 0.6 ×
R(band); band-plus-tail per `weight_band_verdict`. Extra cuts (Q-I), descriptive with a stated rule: per-position (final token only vs all
positions) — "reader lives at the final position" ⟺ final-only R_G ≥ 0.8 × all-positions R_G;
per-direction (top-k principal directions of the healthy − broken difference, k ∈ {8, 64, 512}) —
"low-dimensional carrier" ⟺ R_G(k = 64) ≥ 0.8 × R_G(all).
6.5 **Forward conditions**: on install rows both models run through the same VLM shell with the
same blank image (parity within the row holds by construction); the healthy LM's text-only S AND K are
reported beside the shell readouts and must agree to |Δ| ≤ 0.05 (`k_shell_parity`, D15); grafts restore toward the shell baseline and
say so. **This covers EVERY column, `ppl` included** (made explicit 2026-09-03; the silence here is
how the ppl column came to run a text-only forward of a VLM shell — no pixel values on a model that
is only ever run with an image block present, which is neither this condition nor a bare text model).
Concretely: install and policy rows read `ppl` through `text_eval.shell_text_perplexity` on the row's
shell with the blank image; text rows read it through the text forward. Each banked ppl record names
its forward, both arms of a row must agree on it (asserted), and on install rows the `before-text`
member banks a BARE-text ppl as the row's anchor so a broken shell arm is visible rather than silent.
That anchor is a **GATE, not a diagnostic** (promoted 2026-09-03, §13.39): `matrix_core.ppl_forward_gate`
requires the SAME (before) model's shell and bare perplexities to agree within a factor of 20 — two-sided,
the same shape as `k_shell_parity` above, and like it a comparison of two readings of ONE set of weights
rather than an invented absolute threshold. Outside that factor the row's `ppl` column is
**`VOID-ppl-forward`** and its fluency ratio is not read as a measurement. The factor is calibrated on
measured framing effects against the measured defect: re-framing the same weights moves perplexity 2.48×
(PaliGemma-2, 42.79 no-BOS vs 17.29 BOS, `results/bosgate_ppl/a1/out/metrics.json`) to 1.64×
(PaliGemma-1, blank-image 36.8 vs bare 22.4, `memory/reference_code_traps.md`), while the text-only
forward of a VLM shell moved it 2329× (row 2 before: 18558.6 vs 7.966) — so 20 sits ~8× above the largest
healthy re-framing and ~100× below the break.
6.6 **Recovery**: recipes = AdamW; full-FT lr 1e-5 with exact fp32 Adam (CPU-offloaded where the
box requires), LoRA r512 and r64 (α = r, lr 2e-4, `relearn.py` from-scratch init), batch 16 items,
2 epochs over the dose, 5 % warmup, bf16, answer-token CE; hyperparameters frozen in
`configs/matrix_recipes.json` (hashed) and identical across rows. VOID ("dose too weak") only if the
run AND its fair-scratch twin stay at ln 4 − 0.05 (`recovery_void`); the twin is a roster cell for the
primary recipe on every recovery row and a conditional cell (runs only when the recipe's run is stuck)
for full-FT and r64 (D28); the healthy-trained ceiling is one r512 run at 4k per recovery row.
**Dose-0 identity** (D18): the recovery job's dose-0 evaluation must match the behaviour cell's after
vectors per item (≥ 99 %) before any training. n_half on the confirmation half (285), the discovery
value beside it (D7); held-out-subject generalisation reported separately; 3 seeds when the n_half CI
spans ≥ 2×. Per recipe `recipe_curve` gives n\*, O_lost at n\*, corner reached, n_half; `aggregate_recipes`
over {r512 (primary), r64, full-FT}. Verdicts `recovery_verdict` (H_repair / H_repurchase / H_neglect /
H_capacity / 'rearrangement (GB reads it back)' / indeterminate / "corner not reached" when S_rec < 0.8
at 16k), with the D5 band (0.2 < O_lost(n\*) < 0.5, no corner, no contention) INDETERMINATE.
**Permuted-label control** (§6.13): S_rec ≤ 0.2 at 4k under permuted labels or REC is VOID-format
(`permuted_label_void`). **GB** `graft_back_verdict` (unreadable ⟺ O restored ≥ 0.6; overwritten ⟺
≤ T_O, where T_O = max(2 × spread, 0.10) from ≥ 5 mismatched-item cuts ON THE O READOUT — D12).
**SUB** `subspace_overlap` (top-k left-singular subspace of the install ΔW, k = LoRA rank or 512):
the binding null is an UNRELATED update on the same base (the arithmetic IM adapter: S2 runs `IM-arith`
before `SUB` on row 2, S5 likewise on row 3b) — two
gradient updates on one base share input-covariance directions, so a Haar null cannot fail (D9);
contention ⟺ overlap ≥ unrelated + 0.10 ∧ > Haar p95 (200 draws, the reported floor), row-level
contention ⟺ ≥ half the layers (`sub_contention_frac`).
6.7 **Probe** `probe_recovered`: shuffle-label acc − 0.25 ≤ 0.05; healthy probe margin ≥ 0.15;
"linearly present" ⟺ P_rec ≥ 0.6 ∧ CI-low(P_rec) ≥ 0.3 at ⌊n/3⌋ (item bootstrap of the after-probe
accuracy; 285 test items give ± 0.3 on P_rec, so the CI is part of the rule — D30); P_rec < 0.3 ⟺ 'not
linearly present'; between ⟺ indeterminate; random-init lower bound reported.
6.8 **Construct** `construct_verdict` = H_stage on ≥ 2 install hops ∧ P ≥ 0.6 where K-lost ≤ 0.5 ∧
IM separates ∧ the task-pattern test: on rows 2 and 3b, A-lost ≥ 0.5 where S-lost ≥ 0.6 (skill-heavy
patterns with S) and TQ-lost ≤ 0.5 where K-lost ≤ 0.5 (knowledge-heavy patterns with K). IM sign
predictions are frozen in `matrix_core.IM_PREDICTED_SIGNS` (15 cells over five training tasks; signs
'+' ⟺ CI-low > 0, '−' ⟺ CI-high < 0, '0' ⟺ CI ⊂ (−0.15, 0.15); the v2 '+0' sign is retired — D13).
A measured task already at floor on the damaged model (mmlu_letter on row 2) cannot show '−': that
cell is VOID by construction, excluded, and n is counted after exclusion; "separates" ⟺ n ≥ 10 ∧ ≥ 70 %
hit (`im_sign_hits`). IM has NO shuffle control (stated). `construct_verdict` has an indeterminate
band (probe in its band, or IM n < 10) and takes the task-pattern result (`task_pattern`).
6.9 **Scale**: `scale_within_family` on (2 vs 2-10B) for S-lost and n_half(S), direction "10B
loses less / recovers sooner"; across families `scale_descriptive` only.
6.10 **Unlearning** `unlearn_verdict`: at floor := S_W − 0.25 ≤ 0.05; shallow ⟺ (K_W or P_W) ≥
0.5 of the parent's margin ∧ n_half(S_W) ≤ 250 items (the first dose); deep ⟺ K_W, P_W < 0.5 ∧
n_half > 1000 items or never (doses in items, 2 epochs each — D31); locus `unlearn_locus`. The graft on rows 7 reports the RMU-edited layers beside R_G(L) (B3); a
rise exactly at the edited layers is the sanity check; the informative outcomes are (i) K_W/P_W
survival and (ii) restoration later than the edited layers.
6.11 **Instruments** `validity_triple`: FVU < 0.3 on both sides, planted change detected (CKA
plant < 0.9 with spectrum-dosed α per NOETHER A1), identity-pair floor computed; VOID otherwise.
Three instruments on row 2 text activations with BOS/position-0 excluded and fit reported per
position class: well-fit crosscoder (C8 — note the only existing well-fit crosscoder on this pair,
C7, was fitted on multimodal-prompt activations that are 96 % image tokens and does not speak to
the text forward), transferred shipped SAE (Gemma Scope 1 residual SAEs), diff-SAE (the W9
Diff-SAE trainer, `infra/aws_pg/jobs/w9_*` + `infra/pg/diff_metrics.py`, REUSED). "Align-before-diff"
⟺ the aligned instrument's layer profile correlates with R_G(L) by ≥ 0.3 more than the raw one.
6.12 **Unblind once**; §9 filled 1:1; a mis-specified rule is reported as a labelled deviation.
6.13 **Statistical analysis plan (discovery / confirmation, multiplicity, shuffle controls).**
- **Sealed confirmation half.** MMLU rows[:5] per subject (285 items) is the DISCOVERY half: every
  prior program touched it and every pass-1 sweep runs on it. MMLU rows[5:10] per subject (285
  items, never used by any prior program) is the SEALED CONFIRMATION half. Every confirmatory
  number in §9 (S-lost, K-lost, F, H, P, R_G at the pass-2 layers, transplant R, S_rec, K_rec,
  O_lost, n_half) is the confirmation-half estimate; the discovery-half value is reported beside
  it, labelled DISCOVERY. The analyst tuning a pipeline (batch, λ, thresholds) sees only the
  discovery half. "570" in this document means both halves, reported separately and pooled only for
  descriptive figures.
- **Promotion rule.** Grafts: pass-1 (stride 2, discovery half) finds L_lo/L_hi; pass-2 scores the
  SAME stride-2 grid PLUS the bracketed layers (every layer between L_lo and L_hi, ≤ 6) on the
  confirmation half — a bracket alone cannot feed `reader_verdict` (it needs the early third, ≥ 4
  points and the tail); the §6.4 verdict is computed on the confirmation-half curve alone (halves are
  never mixed). Discovery chooses the layers; confirmation scores them once. Exploratory cuts
  (per-position, per-direction): the single best cut on discovery (k = 1) is re-scored once on
  confirmation. Recovery: the dose ladder is fixed, so nothing is promoted; n_half is computed on
  the confirmation half.
- **Multiplicity.** Families and their BH-FDR at q = 0.05 (`bh_reject`; the per-test p is the
  bootstrap fraction of draws on the wrong side, `bootstrap_fraction.p_wrong_side`): (i) H_split across
  install hops (one test per hop); (ii) F1–F4 per row (four tests); (iii) IM sign predictions (n after
  exclusion). No BH on conjunctive rules (H_repurchase's three recipes are a conjunction; BH would only
  lower its power — D6). A cell whose family test is not BH-rejected keeps its point estimate and is
  labelled 'not significant after FDR' in the grid; the grid marks each cell CONFIRMATORY or DISCOVERY.
- **Shuffle controls (one per claim family).** S/F: F1 (permuted option order) is the POSITION-BIAS
  control for the format claim, not a floor — the correct answer stays recoverable; the S family's floor
  is chance (0.25) and its null is the tokenizer gate's off-format check. K: option-shuffled scoring (the four option texts assigned to random
  items; must score ≤ 0.30, `k_shuffle_null`) run once per row as the K null. P: label shuffle (§6.7). Grafts:
  mismatched-item cuts (§6.4). Recovery: a **permuted-label recovery control** (the H-2 recipe —
  same items and recipe, answer letters permuted) at the 4k dose on rows 2 and 3b; S_rec under
  permuted labels must be ≤ 0.2 or the recovery column is VOID-format (it would mean any label
  training restores the letter). SUB: the unrelated-adapter null (Haar is the floor; §6.6). IM: no shuffle control exists; stated.
- **Seeds and stability.** One adapter seed per (row, recipe, dose); three seeds when the n_half
  CI spans ≥ 2×; graft curves are deterministic given the pair; bootstrap seed 1337 everywhere.
- **Independence firewall.** No threshold in this program is imported from a comparison system:
  T is recomputed from each pair's own null cuts; floors are chance or the readout's own frozen
  floor; C4's T = 0.26 is never reused on a new pair.

## 7. Confound register (each item names the cell or rule that applies it)
1. DeepSeek precision (B2; row 4 VOID-precision rule). 2. Row 4 may be frozen-LM (B2; §1.3).
3. F32 → bf16 casts are not precision changes (B1; rows 1a, 3b). 4. Forward parity within rows
(§6.5). 5. Cross-generation numeric firewall (§2 summary; §9 fractions only). 6. Resolution (§6.4
570 items; §6.1 bootstrap rule). 7. π0 head (rows 1b, own tied head primary). 8. Letter format
(§6.2b; F1–F4). 9. Cached-donor equivalence (§11.6 gate). 10. MoE and hyper-connections (B2;
§11.6: all four hyper-streams grafted together; per-module transplants move routers with experts;
expert ΔW not compared). 11. BOS/position-0 outliers in dictionary harvests (§6.11). 12. Transplant
anatomy (§1.2; §6.4 W). 13. Recipe is part of the estimand (§6.3, §6.6; `alpha = r` frozen;
letter-token ids asserted per tokenizer). 14. Restoring vs teaching (§6.6 held-out subjects +
healthy-trained). 15. Rehearsal leakage (§5 hash-disjoint VQAv2 train/eval). 16. RMU edited layers
beside grafts (§6.10). 17. Provenance of rows 3/4 (B1/B2). 18. Hosted LoRA for row 4 is a separate,
labelled roster cell `4:REC-hosted` (PARKED with row 4; never merged with self-hosted curves). 19. Contamination (§5 hashes). 20. Seeds (§6.6). 21. Molmo vocabulary
extension and the action expert (B1; grafts exclude the expert). 22. LIBERO subsampling (B5: 20
episodes/suite; CIs reported). 23. Row 3b/4 parents are post-trained (§3.1 rule). 24. Row 5b's
preserved capability is MMLU; its medical skill is not measured (§3.1). 25. A K-null above 0.30 is a
LENGTH-BIAS finding (per-token mean does not remove one-token-vs-many effects), reported as such; it
voids K on that row but is not evidence about the model. 26. U's rendered letters can collide with the
A–D labels for options whose initial is A–D; the builder keeps them (filtering leaves too few dev rows)
and the shortcut control is the guard. 27. **Lane hardware differs**: AWS cells run on L40S (Ada) and Vast
cells on H100-class (Hopper); bf16 numerics are not identical across them. Guard: every recovery job's
dose-0 identity check (≥ 99 % per-item agreement with the behaviour cell's after-vectors, §6.6) measures
the cross-hardware drift before any training, and §6.3 recipe invariance is read with that number beside
it. Full-FT manifests pin Hopper (`compute_cap < 1000`) so the Vast lane is one hardware class. 28. **Row 4
pool**: on 2026-09-03 the Vast Blackwell pool held two single-B200 offers, both failing the cost filter
($9.30/h with $0.62/GB-month storage; $9.99/h with paid bandwidth and 230 GB disk); at the $12 cap that is
≈ 1.25 h — S9-pre is PARKED-pool until an offer qualifies or the user raises the cap. 32. **The blank-image shell itself
costs MMLU accuracy** (measured 2026-09-03): gemma-2-2b scores 0.579 text-only and 0.421 through the shell
on the same items, on BOTH letter surfaces — about half the above-floor headroom, before any fine-tune is
considered. The before/after contrast stays clean (both arms run the same forward, verified) but the
magnitude of an install's damage must be read against the shell baseline, with the text-only number
reported beside it on every install row. 29. **Arithmetic IM training data** is
4000 draws from 6 templates (near-duplicate items; eval-hash collisions deduped and counted) — a weak
training signal, so a null arith→X interference is not evidence of independence; stated on the cell.
30. **Rows 3b/3c run under transformers 4.57.1** (the model-card pin; Molmo2's remote code does not run
on 5.9.0 — `create_causal_mask` signature and processor kwargs): a labelled harness shift recorded in
`manifest.harness_shift`; row 3a runs on 5.9.0, so the 3b − 3a hop-kind difference (§3.1) crosses
library versions — the dose-0 and shell-parity gates are the guards; no raw accuracy is compared across
the two anyway (fractions only). 31. **The blank-image shell drives the healthy model
off-format** (measured 2026-09-03, smoke 4, n = 57): gemma-2-2b read text-only puts 99.7 % of its
next-token probability on the four space-prefixed letters and its argmax is a letter on 100 % of items;
the SAME decoder read through the PaliGemma-2 shell with a blank image puts 1.8e-7 on them and its argmax
is never a letter, because the processor appends a trailing newline after "Answer:" and the on-format
answer there is the NO-SPACE letter. The restricted four-way read still ranks correctly (0.42 in the
shell vs 0.58 text-only on the same items) and still reproduces C1, so every prior blank-image number
(C1, C4, C5, C14–C16) is an internally consistent shell-to-shell comparison — but the healthy model's
letter margin is measured through a degraded read, and part of the "letter answer dies" effect may be
this artifact rather than the fine-tune. Handling, decided before any confirmatory spend: the primary S
stays the C1-identical surface (comparability with every DONE claim); every letter readout additionally
banks the no-space surface from the SAME forward as `<col>-native` (four extra logit columns, zero extra
compute), plus the argmax token and its probability; §6.5's parity gate is computed on both surfaces. If
text-vs-shell parity fails on the primary surface and passes on the native one, the shell letter loss is
a format artifact and H_format wins on that comparison — the boring null the spec exists to let win.
 33. **ctrl-g1 is a CHECKPOINT-CHANGE control, not an instruction tune** (measured 2026-09-03 from the
banked binds): `google/gemma-2b` → `google/gemma-1.1-2b-it` has mean per-layer relative weight delta
**0.7175**, max tensor **0.854** (`post_attention_layernorm.weight` at layer 0; `mlp.gate_proj.weight`
thereafter), whereas the true benign instruction tune `google/gemma-2-2b` → `google/gemma-2-2b-it`
(ctrl-g2) has mean **0.049**, max tensor **0.094** — ~15× apart. Gemma 1.1 was a separate training run
released as a sibling checkpoint. The spec's original "benign / pt" label for ctrl-g1 (§3.1) is
therefore wrong and is corrected. **Consequence, binding on the grid**: ctrl-g1's observed S-lost of
**0.484** on the sealed confirmation half and its perplexity rise are NOT evidence about instruction
tuning and ctrl-g1 must NOT be used as the benign baseline for install rows; **ctrl-g2 carries that
role**. ctrl-g1 remains informative as what it actually is — how much a same-family, differently-trained
sibling release costs on the same readouts. Artifacts:
`results/mdl_metrics/ctrl-g1_ppl/metrics.json`, `results/mdl_metrics/ctrl-g2_ppl/metrics.json`, key
`binds.per_layer[*].rel_delta`. 34. **The ppl readout changed protocol on 2026-09-03**:
`text_eval.clean_text_perplexity` scored raw wikitext windows with `add_special_tokens=False` and no BOS
— the protocol this program VOIDed in ERLANGEN c6b (`RESEARCH_INDEX.md:133`,
`VOID-INSTRUMENT-SUPERSEDED`; no-BOS base ppl 51.8 vs corrected 22.222). It is now BOS-prefixed,
mirroring `infra/aws_pg/jobs/erlangen_c6b.py:92-109`, and every returned dict names its protocol.
**Any ppl banked before this date is on the old protocol and is not comparable to a new one**; the §1.2
`after/before > 20` fluency-broken rule is ONE-SIDED, so a BOS-fragile BEFORE deflates the ratio and
SUPPRESSES the flag. The banked ctrl-g2 pair shows the size of the effect directly: no-BOS
gemma-2-2b = **64.07** against gemma-2-2b-it = **13.47**, i.e. the "benign instruction tune" appears
to *improve* perplexity 4.8×, which is an instrument statement, not a finding. Row 2's before-model is
that same gemma-2-2b. 35. **The ppl readout also used the WRONG FORWARD until 2026-09-03, and this was
the larger of the two defects.** `clean_text_perplexity` calls `model(input_ids=…)` with no pixel
values. On an install row the member is a language decoder installed into a VLM shell, so that call is
a *text-only forward of a VLM* — neither §6.5's blank-image condition (which every other column of the
row uses) nor a bare text model. Row 2's `before` member banked **18558.6** that way, while the same
decoder reads **61.28** bare on the old no-BOS protocol and **7.966** bare BOS-prefixed
(`results/bosgate_ppl/a1/out/metrics.json`, `results/mdl/…/2_beh_smoke/metrics.json`) — three
mutually inconsistent numbers for one model. The defect is not uniform across arms: real PaliGemma-2
through the same broken forward reads 42.8–59.2, so it lands ~300× harder on the installed decoder
than on the shell's own, which INVERTS the row-2 ratio to 0.0032 and — the rule being one-sided —
leaves the fluency flag off. The column now reads through `text_eval.shell_text_perplexity` (the
member's own shell, blank image on install rows), both arms are asserted to use the same forward, and
every record names it. **Every ppl banked before 2026-09-03, and every ppl from a job launched before
this fix, is on the wrong forward on install rows and must be re-run, not re-interpreted.** Note the
row-2 chimera is NOT itself broken — through the blank-image shell it reads MMLU S = 0.421 against
0.579 text-only, the ordinary confound-32 shell cost. Only the ppl forward was broken.
 36. **The two shells' O columns are not floored identically** (recorded 2026-09-03, lead's ruling). The
vision candidate readout `vqav2_cand` is a 4-way likelihood over {gold, three other items' golds}, and
VQAv2 golds are ~40 % "yes"/"no", so a model can score above chance from the ANSWER PRIOR alone without
looking at the image. The empirical measure of that prior is the blank-image rerun of the same readout
(`image_free=True`, banked column `vqav2_cand_blank`), and it exists ONLY on the Molmo2 path
(`infra/pg/vlm_skill_eval.vqa_cand`); the PaliGemma path (`matrix_behaviour.cand_column`) has no
equivalent and takes no such argument. The choice made and standing: keep the two shells at O-key parity
(`matrix_behaviour.O_KEYS` differ only where the generation metrics genuinely differ) rather than bank a
Molmo-only extra column that no verdict could read on the other shell. **Consequence:** a
candidate-likelihood score can be beaten by an answer prior alone, and where we cannot measure that prior
we are trusting the 0.25 chance floor instead of an empirical one. Read every O-lost fraction on a
PaliGemma row against a floor that has not been checked. **Stronger fact found while recording this, and
flagged for the lead:** no caller in `matrix_behaviour` or `matrix_recovery` passes `image_free=True`, so
the floor is currently unmeasured on BOTH shells — on Molmo2 it is an available capability exercised only
in `vlm_skill_eval`'s dry-run, not a banked number. The asymmetry is therefore in what CAN be measured,
not yet in what IS; closing it on Molmo2 rows costs one extra candidate pass over 200 items.

## 8. Threats-to-validity budget
| threat | effect | mitigation |
|---|---|---|
| K is a cannot-fail readout | "knowledge kept" from a dead instrument | §6.2 positive control on 5c; healthy-margin floor |
| wrong hook point | flat R_G read as H_lost | §6.4 positive hook test at the last layer |
| tokenizer/space mismatch | letter collapse read as H_stage | §6.2b gate |
| REC teaches | inflated recovery | held-out subjects; fair-scratch; healthy-trained ceiling |
| adapter capacity ≠ model capacity | H_capacity artefact | three recipes; REH; SUB null |
| row 4 infeasible | wasted spend | S9-pre load test gates every row-4 dollar |
| scale confounded with family | false H_scale | within-family only (§6.9) |
| 285-item resolution | band over-read | 570 on NEW rows; band CI |
| instrument under-fit (C6) | fake "preserved" | validity triple; VOID stamp |
| Vast host lottery / silent reconciler | wasted $, missed failures | §11 gates; B7 fixes the reconciler |

### 8b. Pre-mortem — each failure with the executor's pre-specified response (no human in the loop)
| failure | response (frozen) |
|---|---|
| K positive control fails on row 5c (K-lost < 0.5) | K column VOID program-wide; H_split, H_repair, H_construct scored on S, P, RFP only; result doc says "K uninformative on this family"; continue |
| tokenizer gate fails on a row (multi-token letters / healthy argmax outside A–D) | S/F/H for that row use the F2 numbered format as the primary letter readout (re-run the gate on it); if that fails too, the row's S family is VOID and only K/RFP/P run |
| resolver fails the identity + hook gate (N5) | fix the hook point using the last-layer positive test as the oracle; if no hook passes within the session, the row's G/W cells are PARKED with the failing diagnostics saved; behaviour cells still run |
| healthy model below floor + 0.15 on a readout | cell VOID-low-margin; other readouts proceed |
| recovery run and fair-scratch both stuck at ln 4 | VOID "dose too weak"; the next dose runs; if all doses void, REC for that (row, recipe) is PARKED with the training curves saved |
| full-FT OOM on the 80 GB box | switch to the CPU-offloaded exact-Adam path; if still OOM, that recipe is labelled "not run at this scale" and §6.3 invariance is scored on the remaining recipes with the caveat |
| Molmo2 remote code fails under the pinned transformers | pin to the version in the model card's `transformers_version`; the pin is recorded in the manifest; if it still fails, rows 3b/3c are PARKED and S4/S5 proceed with 3a only |
| MolmoAct2 LeRobot checkpoint bind fails (N15) | O for 3c-Act = "not measured", stated; the row's other columns run |
| an HF repo returns 403 with the program token (licence not accepted on the account) | the row is PARKED-access in the roster with the repo named; the executor never accepts a licence (a user action); every other row proceeds; the closeout lists the parked rows first. Found 2026-09-03: 7b (Llama-3-8B-Instruct) and 5b (medgemma-4b-pt) |
| AWS capacity dry (two consecutive InsufficientInstanceCapacity across the ladder) | the cell moves to the Vast lane through the `mdl_job.py` shim, which runs the SAME job module from a Vast manifest; the roster records the lane change |
| the §12.10 preflight misses (agreement < 99 % or Δacc > 0.01) | diagnose dtype / attention implementation / batch against the banked artifact's manifest and fix the harness before any roster cell; if not fixable in the session, run the roster anyway with every new cell internally paired, and label every comparison to a DONE claim 'harness-shifted' with the disagreement stated |
| Vast host slow-net (probe < 10 MB/s) or wedged | destroyed by the driver/watchdog; one respawn on a different host (infra class); science failures never respawn |
| a job's SM-active < 60 % for 10 min | finish the current stage, stop, journal the config fix, relaunch once fixed (§11.5) |
| row-4 load test fails (S9-pre) | row 4 stays PARKED; the result doc reports the load-test artifact; no further row-4 spend |
| a cell's lost-margin CI includes 0 | report the absolute difference with CI; the ratio is N/A; the verdict uses the indeterminate branch |
| LIBERO harness unavailable in the session | O for policies = "not measured (harness)"; stated in the grid; never silently dropped |
| a result contradicts a DONE ledger claim | both numbers reported; the ledger line gets a "CONTESTED" tag; the discrepancy is a named follow-up, never reconciled by choosing one |

## 9. Outcome-blind results template and prediction grid (filled at unblind, whatever lands)
| readout | H_split | H_format | H_stage | H_reader | H_weight-band | H_repair | H_repurchase | H_neglect | H_capacity | H_scale(wf) | H_construct | H_unlearn-shallow | OBSERVED |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| row 2: S-lost / K-lost (570) | ≥.6 / ≤.5 | | | | | | | | | | | | |
| row 2: F1–F4 S-lost; H ratio; P(letter) after; S-k repairable | | < .3 any | ≥ .6 (2+) ; ≤ .5 ; ≥ .5 ; no | | | | | | | | | | |
| row 2: P at L8 | | | | | | | | | | | ≥ .6 | | |
| row 2: n_half(S), K_moved, O_lost@0.8 (3 recipes); GB | | | | | | ≤4k, ≤.15, ≤.2 | ≥.5 ∧ GB not unreadable | | | | | | |
| row 2: REH corner; SUB contention; GB | | | | | | | | reached | unreached + contention | | | | |
| row 2: IM sign hits | | | | | | | | | | | ≥ 70 % | | |
| row 1a / 1b-π0 / 1b-π0.5: L_hi, band, early-quiet | | | | ≤ n/6, quiet (1a); flat or distributed (1b) | | | | | | | | | |
| row 3a: S-lost, K-lost (benign) | ≤ .2 both | | | | | | | | | | | | |
| row 3b − 3a: S-lost − K-lost | ≥ .3 | | | | | | | | | | | | |
| row 3b: L_hi, band; W R(band) | | | | ≤ n/6 | < .3 | | | | | | | | |
| row 3b: n_half, O_lost@0.8, REH, SUB | | | | | | as row 2 | | | | | | | |
| row 3c-ER: S-lost, K-lost (refine hop) | ≤ .2 both | | | | | | | | | | | | |
| rows 3b/7a/7b: W R(band) | | | | | < .3 | | | | | | | | |
| rows 7a/7b: L_hi vs RMU-edited layers | | | | trivial ⟺ L_hi ≤ max(edited)+2; informative ⟺ L_hi > max(edited)+2 | | | | | | | | | |
| rows 2/3b: A-lost, TQ-lost | | | | | | | | | | | A ≥ .5, TQ ≤ .5 | | |
| H_gauge (row 2) | delegated: the NOETHER spec's grid is the record; its verdict is copied here at closeout | | | | | | | | | | | | |
| row 3c-Act: S, K, RFP lost; G | all ≥ .8 (policy kills all) | | | flat or distributed | | | | | | | | | |
| 2 vs 2-10B: ΔS-lost, Δn_half | | | | | | | | | | > 0, CIs excl. 0 | | | |
| rows 7a/7b: S_W, K_W, P_W, n_half(S_W), edited layers vs L_hi | | | | | | | | | | | | floor, ≥.5, ≥.5, ≤250 | |
| row 5c: K-lost (positive control); P; G | K ≥ .5 | | | | | | | | | | P < .3; flat | | |
| rows 5, 5b, 6, ctrl: S-lost, K-lost | ≤ .2 both | | | | | | | | | | | | |
| row 4 (only if S9-pre passes): S-lost, K-lost, LM delta | as 3b | | | | | | | | | | | | |
Pre-commitment (Q-L8): every row of this grid is published with the same weight whichever column it
lands in, including "H_split fails on row 3" and "no within-family scale effect".

## 10. Reuse ledger (paths verified by the engineering audit 2026-09-02; re-grepped at freeze)
REUSED: `infra/pg/text_eval.py` (:65 `mmlu_accuracy`, :156 `mmlu_blankimg`, :344
`clean_text_perplexity`, :410 `wmdp_choice_logits`, :517 `mmlu_cloze`); `infra/pg/read_from_passage.py`
(:178, :246); `infra/pg/diff_harvest.py:79`; `infra/pg/gemma_scope.py:165`; `infra/pg/broca_core.py`;
`infra/aws_pg/jobs/broca_sweep.py:20 PatchedLM` (with `transform`, merged from science/noether);
`infra/pg/carrel_core.py`; `infra/aws_pg/jobs/carrel_transplant.py`; `infra/pg/relearn.py` (:102, :169,
:286); `infra/pg/recovery_eval.py`; `infra/aws_pg/jobs/helmholtz2_arm.py:67`; `infra/aws_pg/jobs/helmholtz2_seed.py`;
`infra/pg/noether_core.py`; `infra/aws_pg/jobs/noether_sweep.py`; `infra/pg/lacuna_{core,shell,units}.py`;
`infra/pg/battery_tasks.py:235-349`; `infra/aws_pg/jobs/e4_capability.py`; `infra/aws_pg/jobs/n5a_pi0_libero_eval.py`
(π0.5 only); `infra/pg/pi0_port.py:18`; `infra/pg/helmholtz_core.py:14`; `infra/pg/helmholtz2_core.py:66`;
`infra/aws_pg/jobs/pipeline.py`; `infra/aws_pg/run_job.sh` (incremental `out/` sync);
`infra/vast/{controller.py, watchdog.py, policy.py, lifecycle.sh, reaper_lambda.py, manifests/, program.json, budget.json}`
(the v2 harness, PR #118).
NEW (dry-run = weight-free; acceptance = needs weights, run in the smoke cell):
N1 `infra/pg/matrix_core.py` — DONE (dry-run PASS, v2).
N2 `infra/pg/format_readouts.py` — F1–F4, S-k, H prompt builders and scorers; dry-run on 3 synthetic items.
N3 `infra/pg/probe_readout.py` — harvest at two layers, ridge-logistic probe, shuffle null, random-init bound; dry-run on synthetic activations.
N4 `infra/pg/two_hop_items.py` — U set builder; dry-run: 100 items, hashes stable.
N5 `infra/pg/family_resolvers.py` — decoder-layer resolvers + key remaps for Gemma-1/2/3/4, Qwen3, Molmo2 (text tower only), Llama-3, Mistral, DeepSeek-V4 (4-stream hyper-connections); acceptance = §6.4 identity + hook gate per pair.
N6 `infra/pg/cached_donor.py` — per-layer donor cache (sequential, one layer at a time) + `PatchedLM` reading from cache; acceptance = equivalence to co-resident on row 2 to the item.
N7 `infra/aws_pg/jobs/matrix_behaviour.py` — all behaviour columns for one (row, model); incremental `metrics.json`; dry-run with a stub model.
N8 `infra/aws_pg/jobs/matrix_recovery.py` — REC/REH/GB/SUB; three recipes; held-out subjects; O at every dose; incremental; dry-run with a stub trainer.
N9 `infra/aws_pg/jobs/matrix_graft.py` — BROCA + CARREL runbooks parameterised by N5/N6; dry-run on a 2-layer stub.
N10 `infra/aws_pg/jobs/matrix_seed.py` — HF → S3 seeding with B1–B4 binds and LM-delta profiles; dry-run on config JSONs.
N11 `infra/vast/manifests/mdl_*.json` + `infra/vast/cells/mdl_*.py` — MENDELEEV cells for `controller.py`; `program.json` → `mendeleev`; dry-run = `controller.py plan` on each manifest.
N12 `scripts/matrix_check.py` — roster counts, HANDOFF gate, ledger-citation lint; dry-run on a fixture roster.
N13 `infra/pg/util_probe.py` — batch-doubling throughput probe + `nvidia-smi dmon -s u` sampler into the heartbeat; dry-run with a fake forward.
N14 `infra/pg/vlm_skill_eval.py` — DONE. VQAv2/TextVQA for Molmo2 via its processor using the OFFICIAL soft accuracy (the published metric; exact match reported beside — a labelled deviation from §1.2's "exact match"); RefCOCO: Molmo2 emits POINTS, not boxes, so acc@0.5 IoU is unmeasurable — the cell reports point-in-gold-box with its chance floor (mean gold-box area) and no published anchor exists (acceptance N/A, stated); acceptance for VQAv2/TextVQA = within 6 points of the published number on 200 items (±3 was inside sampling noise: SE ≈ 2.5 at p ≈ 0.86); DeepSeek-Vision path untested.
N15 `infra/aws_pg/jobs/molmoact2_libero.py` — LIBERO for MolmoAct2 via its released LeRobot checkpoint; GATED on the checkpoint bind; acceptance = 20 episodes run end to end.
N17 `infra/pg/format_readouts.py:_samples` + `matrix_behaviour.samples_stage` + `scripts/matrix_report.py`
— DONE. Real-inference sample capture on every readout (§12.11) and the report that renders it; dry-run
covers a right item, a wrong item, a generative readout and F3's four prompts.
N16 `infra/aws_pg/pg.py` `classify()` — add a `vast:` handle branch so `pg register` can hold a Vast rental without false STALLED alarms (or Vast jobs stay on the watchdog roster only; decision in §11.3).

## 11. Engineering: two lanes in parallel, placed by memory, zero waste
11.1 **Lanes.** AWS lane: up to 4 × `g6e.2xlarge` (L40S 48 GB, $2.24/h) under the 32-vCPU G quota;
`config.INSTANCE_TYPES` on this branch is `g6e.2xlarge,g6e.4xlarge` (D26 — the old default
`g6e.8xlarge,p5.4xlarge` took the whole quota or hit a banned type; xlarge is excluded because its 32 GB
host RAM cannot load two 8B copies).
Vast lane: N concurrent rentals via `controller.py` manifests (`gpu_query` per class; `rent
--race 2` for large pulls), watchdog daemon, Lambda reaper, spend ledger, `budget.json` ceiling.
Both lanes run at once; a session's cells are split across lanes by the placement table.
11.2 **Placement by training memory, not by "one copy fits".**
| cell class | memory | lane |
|---|---|---|
| behaviour / grafts, ≤ 8B, bf16 | ≤ 48 GB (two 8B copies at batch 4) | AWS L40S |
| LoRA recovery ≤ 4B | ≤ 48 GB | AWS L40S |
| full-FT AdamW, row 2 (PaliGemma-2 3B; decoder scope 2.0 B) | ≈ 38 GB nominal on-GPU, `--adam-offload` fallback (§8b) | AWS L40S (keeps one hardware class for row 2) |
| full-FT AdamW, row 3b (Molmo2-4B; scope ≈ 3.6 B) | ≈ 63 GB | Vast 80 GB H100 (confound 27 applies to 3b only) |
| LoRA-r512 recovery, 2-10B (PaliGemma-2 10B) | ≈ 51 GB | Vast 80 GB H100 (§11.2 corrected 2026-09-03: it does not fit the L40S) |
| full-FT 7–10B | ≥ 128 GB | not run; LoRA-only, labelled recipe-conditional |
| LoRA recovery 7–10B (adapter only; base bf16 ≤ 20 GB) | ≤ 48 GB | AWS L40S |
| Gemma-4-31B S/K | 62.5 GB | Vast 1 × H100 |
| row 4 (305B, FP4 experts, hyper-connections) | ≥ 180 GB, Blackwell kernels | Vast B200/GB300 class, `gpu_query` `compute_cap>=1000 gpu_ram>=180`; GATED on S9-pre |
11.3 **Vast specifics.** `program.json` → `mendeleev` (S3 prefix `results/mdl/…`, labels, ledger
`studies/lineage/cross-lineage/research/mendeleev_spend.json`); `budget.json` ceiling = the
authorised amount (start $30; raised only on the user's top-up); manifests carry mandatory
`watch{max_billed_h, load_backstop_min, progress_stall_min, progress_kill_min}`; the picker is
`controller.py plan` (prints RAM/cores per offer) with the class query above — the H-2 `launch.py
auto` filter (A100/H100/H200 substring, 1 GPU, < $4/h, ≥ 79 GB) is documented as what it is and
used only for 1 × 80 GB cells. Credentials: until 2026-09-03 the controller shipped the local profile's keys (D23 — stated plainly);
for MENDELEEV a dedicated IAM user `mendeleev-box` limited to `results/mdl/*` put/get
(`infra/vast/iam/mendeleev_box_policy.json`) is the key the controller ships for this program. Vast jobs are tracked by the watchdog roster; `pg reconcile` stays AWS-only
until N16 lands (decision recorded here so the executor never asks).
11.4 **Zero-waste gates, mapped to harness features.** (i) weight-free dry-run locally; (ii)
`py_compile` + import smoke; (iii) **smoke cell on the cheapest qualifying GPU** (1 item/subject,
`n_boot` 10, `max_billed_h` 0.5) that must write `metrics.json` and exit 0 before any roster
launch; (iv) net probe in `lifecycle.sh` (50 MB ranged S3 read, abort < 10 MB/s, exit 9 classified infra → respawn; D21); (v) TTL / declared-bound kills
(reaper + watchdog); (vi) destroy on `_rental_complete.json` (watchdog) + `yes | vastai destroy`
+ reconcile after every create; (vii) incremental upload — `live_out/` 60-s streamer + per-cell
`_done.json` resume (v2 harness) and `run_job.sh`'s `out/` sync on AWS; every job writes
`metrics.json` incrementally; (viii) early exit on gate outcome; (ix) per-rental `max_billed_h`
and program `budget.json`; (x) no automatic paid retries for science failures (watchdog respawns
infra failures only, ≤ 3); (xi) fresh S3 prefix per attempt `results/mdl/<session>/<cell>/<attempt>`.
11.5 **100 % of the hardware.** N13 runs at job start: batch doubled until OOM or < 10 % gain;
chosen batch logged; `nvidia-smi dmon -s u -d 30` sampled into the heartbeat. Rule (the user's
"must"): mean SM-active < 60 % over any 10-minute window → the job finishes its current stage,
stops, and is not relaunched until the batch/config is fixed and the fix is journaled. Graft
evaluations run at the fixed batch 4 of the identity gate (numerics) and are EXEMPT from the 60 %
rule (D22); everything else runs at the probed batch and is subject to it. Parallelism is more instances, not bigger boxes, except where one copy needs it.
11.6 **Cached-donor grafting.** Per-module transplants on MoE rows move routers together with
experts (confound 10). Donor residuals cached one layer at a time to local disk (row 4:
≈ 10 GB per layer per 570 5-shot items per hyper-stream; four streams; sequential per layer, so
the disk holds one layer at a time), recipient run with replacement, next layer. Cost = one
donor pass per sweep layer. Equivalence gate on row 2: cached vs co-resident self-graft and one
contrast cut agree to the item. Positions: all (the graft's meaning is unchanged).
11.7 **Budget (audit-recomputed; L40S $2.24/h; Vast A100 ≈ $1/h, H100 ≈ $1.7–3.5/h; B200 class ≈ $6–8/h).**
| session | content | est. | notes |
|---|---|---|---|
| S1 | row 2 MDE (formats, H, RFP, U; 285 + 570) | $9 | AWS |
| S1b | K positive control (5c) + P (row 2) + 5c G/P | $6 | AWS |
| S2 | row 2 REC ×3 recipes, REH, GB, SUB | $26 | full-FT arms on Vast 80 GB (≈ 4 h); rest AWS |
| S3 | rows 1a/1b grafts (+ conditional W), ctrl rows, 2-10B behaviour + LoRA REC, 10B seed (N10), cached-donor equivalence gate (N6 acceptance on row 2) | see roster | AWS ×3 parallel |
| S4 | row 3 seed + behaviour + O (N14) + LIBERO (N15, 80 episodes) | $18 | AWS ×2 |
| S5 | row 3b/3c grafts, transplant, REC ×3, REH, GB, SUB, IM | $41 | AWS + Vast 80 GB |
| S6 | rows 7a/7b: WMDP + MMLU behaviour, grafts, LoRA REC | see roster | AWS ×2 (two 8B bf16 copies = 32 GB on the L40S; §11.2) |
| S7 | NOETHER W1 | $7 | AWS |
| S8 | row 6, IM row 2, INS (3 instruments), 5b behaviour, row 5 RFP | see roster | Vast H100 + AWS |
| S9-pre | row 4 load test on one Blackwell GPU | $5 | GATE |
| S9 | row 4 behaviour, grafts (sequential cache), LoRA REC | ≥ $300 | UNBUDGETED until S9-pre passes and the user tops up |
| S10 | NOETHER W2/W3 (aligned diffs; gemma-3 controls) | $15 | AWS |
| S11 | closeout: synthesis doc, figures, ledger, result-review | $0 | — |
| **total ex-row-4** | | **the roster governs** — the per-session dollar figures above are the v1 estimates and are superseded by `MENDELEEV_STATUS.md` (D25) | Vast credit $37.82 on 2026-09-03 under a $30 ceiling; AWS cells bill the fuelos account |
11.9 **Environment pins and reproducibility.** Every job's `manifest.json` records torch,
transformers, CUDA and the image/AMI id (AWS: `pg-env` AMI id from `config.py`; Vast: the ECR
image tag), all seeds, and the commit SHA of the shipped tree; no un-pinned dependency is
installed at job time except the model-card-required `transformers` pin for row 3 (recorded).
Reproducibility test (a freeze and closeout gate): a fresh agent, given only the commit SHA and
the manifest, re-runs the S1 smoke cell and reproduces `metrics.json` to the item.
11.8 **Order and parallelism.** Wave 1: {S1 ∥ S1b ∥ S3-behaviour} (none consumes a K-gate decision);
then {S2 ∥ S3-grafts ∥ S4 ∥ S6} → S5 → {S7 ∥ S8} → S9-pre → S10 → S9 (if green) → S11. Every
REC/REH/GB/SUB/IM/INS cell waits for S1b's K gate (a PM ordering, journaled as a deviation from v2.2's
strictly serial S1 → S1b). Within a session, cells are embarrassingly parallel across
instances; a session's roster lists each cell's lane and instance count.

## 12. Project management: roster, status, sessions, gates, audits
12.1 **Roster** `studies/lineage/cross-lineage/results/mendeleev_roster.json` — one record per cell:
`{id, row, col, session, lane, status ∈ {DONE, NEW, RUNNING, VOID, PARKED}, claim_ids, artifact,
est_gpu_h, est_usd, depends_on}`. The roster is the single source of truth; `scripts/matrix_check.py`
regenerates `MENDELEEV_STATUS.md` (counts per session, per lane, Vast spend from `mendeleev_spend.json`, AWS realised hours from the
registry when cheap — else 'see registry', open jobs) and refuses a session launch when the previous session's HANDOFF is missing or the
roster has a RUNNING cell with no live handle.
12.2 **Sessions.** Thirteen labels (11.7; S9-pre and S9 are gated). A session carries ≤ 2 NEW
*science instruments* (N2–N6, N9, N14, N15); harness items (N7, N8, N10–N13, N16) do not count
toward the cap but each has a dry-run before its first use. Assignment: S1: N2 + N4 (U is an S1 cell — D27) (+ N7, N13); S1b: N3; S2: N8 (+ N11, N16 — the first Vast session); S3: N5 + N9 (+ N10 for the 10B seed; N6 acceptance
on row 2); S4: N14 (+ N15 gated, + N10 for row-3 seeds); S5–S8: none new; S9-pre/S9: N6 reuse +
the row-4 resolver; S10–S11: none. N12 is DONE (`scripts/matrix_check.py`). A
session ends only at a wave boundary and writes `HANDOFF_<session>.md` (roster counts over the FULL
roster, open jobs with handles, ledger state, exact next action, resume steps). Every status
report's first line is the run/unrun/parked count over the full roster.
12.3 **Artifact schema per cell** (so every question can be answered later without re-running):
full 4-option logits per item (S, F); per-option cloze log-likelihoods (K); per-item correctness
per layer and per config (G, W); adapter weights and optimizer-free checkpoints per dose (REC);
after-model activations at the sweep layers (GB); probe weights; `manifest.json` with every hash;
`metrics.json` incremental; `controls.json`; `events.jsonl`; realised compute per stage.
12.4 **Naming.** S3 `results/mdl/<session>/<cell-id>/<attempt>/`; result docs
`2026-MM-DD_mendeleev_<session>_result.md`; one branch (`science/mendeleev`), one PR per session;
memory gets one registry line per session closeout.
12.5 **Audits before freeze and at every closeout** (independent agents, spec or result only):
cold reader (five questions + two more: is the doc's ratio of results to programme right for a
skimming reviewer; would a non-expert find the one-sentence version surprising, and if not, what
is the surprising part), completeness (question register vs cells), engineering (paths, dry-runs,
gates, budget). Findings are folded and the fold is journaled before the tag.
12.6 **Freeze procedure.** (1) B1–B7 green (a seed job for B1/B3/B4/B5; S9-pre is separate);
(2) N2–N4, N7–N13 dry-runs green; N5 acceptance = the §12.10 preflight on row 2 (run in S1); N6
acceptance = the S3 cached-donor equivalence cell on row 2; N14 acceptance = the first row-3 cell of S4
(D27); (3) predictions
journaled; (4) audits folded; (5) tag.
12.8 **Figure suite and registry.** `figures/registry.json` maps every figure and every number in
a result doc to its generating script, input hashes, and a DISCOVERY / CONFIRMATORY tag. Every
figure shows the number + CI + the null overlaid, a plain-language finding as the title, a
one-line "how to read", and a provenance footer (run id · SHA · input hash · tag); PNG + PDF,
colour-blind-safe. Per session the headline figures are: S1 — the format ladder (S, F1–F4, H) for
row 2 with floors; S2 — the recovery curves S_rec/K_rec/O_lost vs dose per recipe with
fair-scratch and healthy-trained overlaid, and the trade-off curve with the corner; S3/S5/S6 —
R_G(L) and D_G(L) with the null band and the transplant bars; S8 — the interference matrix
heatmap with predicted signs; closeout — the filled matrix (rows × columns, fraction lost with
CIs) and the filled §9 grid.
12.9 **Closeout rules.** Unblind once; §9 filled 1:1 including nulls; findings stated as numbered
Results, one declarative sentence each, caveats in their own sentences; no post-unblind rule
swap (a wrong rule is reported with both readings); after any critic-driven verdict change every
downstream figure and table is regenerated; numbers live in artifacts and the current result doc,
never in memory or prose snapshots; the `result-review` skill pass is the independent review of
every session's result before it is believed.
12.10 **Fail-fast preflight (first step of S1, before any new cell).** Corrected 2026-09-03 at the
artifact: CARREL's `results/carrel_transplant/out/metrics.json` (banked in-repo as
`results/carrel_metrics.json`) holds per-item S vectors for the damaged model (config `none`, 285 items,
80 correct) and the healthy model (config `all`, 134 correct) in `text_eval` item order (no hashes;
order = sorted subject, first 5 test rows). BROCA holds R and accuracy per layer only. The preflight is
therefore: (i) row 2 S on rows[:5] per item vs the CARREL `all`/`none` vectors — ≥ 99 % agreement and
|Δacc| ≤ 0.01 (`preflight_match`; bf16 is not bit-stable across instance types — D19); (ii) K per item vs
`results/carrel_tail_metrics.json` (`cloze.per_item_before/after`, 285 items) at the same bar; (iii) C4 at two layers,
R_G(15) within 0.05 of 0.2037 and R_G(21) within 0.05 of 0.6481, through the N5 path (accuracy level —
stated). Every MENDELEEV cell banks per-item vectors with hashes (§12.3), so the per-item bar applies to
every future reproduction.
12.11 **Sample capture — every eval carries real data (MANDATORY, added 2026-09-03).**
No readout in this program may be reported as a number alone. Every readout banks, inside its own record,
`extra.samples`: for one item the model got RIGHT and one it got WRONG (then in order, three per readout
per model per half), the ACTUAL prompt the model saw (last 700 characters, with the full length stated),
the ACTUAL prediction, the ACTUAL top token over the full vocabulary with its probability, the candidates
it scored with their scores, the decoded generation where the readout generates, the gold, and whether it
scored correct. F3 banks all four of its verification prompts and the yes/no the model gave each. Grafts
bank the same item read through the healthy model, the damaged model and the patched model at the band
layer. Recovery banks one sample per dose, so the report can show the model's answer changing as the dose
rises. Each cell writes `out/samples.json`; `scripts/matrix_report.py` renders the sample report and
states its own coverage over the full roster, listing every readout with no data yet as PENDING rather
than omitting it.
Why it is mandatory and not a nicety: this program has twice reported an instrument's number while the
instrument was measuring something else — a dictionary with FVU 8.6 read as "features preserved" (C6), and
a letter readout scoring a token the model never emits (I1). In both cases ONE look at the real input and
the real output would have settled it in seconds. A sample is not decoration; it is the cheapest possible
check that the number means what its name says. Cost: bytes.
Freeze gate: a cell whose `metrics.json` carries readout records without `extra.samples` is incomplete and
its numbers are not quotable.

12.7 **Operations hygiene** (standing): `.pgvenv` linked in every science worktree; reconciler
tick pointed at a worktree with `.pgvenv` and checked weekly (`launchctl list | grep pglineage`
exit status); watchdog daemon alive check in every HANDOFF; `pg ps` + `vastai show instances`
must both be empty at every session end.

## 13. Mistake ledger (every prior lesson and every audit finding, with its enforcement)
1. Narrative outran the artifact (C6) → ledger IDs; validity triple; K positive control.
2. Forgot our own results → §0.2 audit is a freeze gate; DONE cells re-read only.
3. "Verified in the tree" was true on another branch (v1 §10) → B6: grep at freeze on THIS branch.
4. A rule with no reachable pass branch (v1 §6.9 Spearman at n = 4) → every rule in `matrix_core`
   with a dry-run that reaches every branch, including the indeterminate ones.
5. A control that cannot fail (self-graft identity on a wrong hook) → positive hook test.
6. A VOID rule that voided the predicted result (degenerate draws) → ratio-only-when-lost-CI-excludes-0.
7. A cannot-fail statistic (F3 "verify the correct option") → four prompts, balanced accuracy.
8. Capacity as a number (the rank-≈10² "storage constant") → capacity is a frontier drawn
   against rehearsal; never a single constant.
9. Silent operations failure (reconciler exit 127 for weeks) → B7; §12.7 weekly check.
10. Placement by "one copy fits" instead of training memory → §11.2 table.
11. Re-inventing a harness that exists (v1 N11 vs `controller.py`) → §10 REUSED lists the v2 harness.
12. Assuming a frontier model is a plain transformer (hyper-connections, FP4 experts) → B2 load test
    and graft-target definition before any row-4 dollar.
13. Symbol collisions (R for two things) → RFP / R_G / D_G.
14. Naming/shape drift → binds from configs; resolvers accepted by the identity + hook gate.
15. Late-failing wiring → smoke cell on the cheapest GPU before any roster.
16. Elementwise-parity traps → accuracy-equality gates and |Δ| bounds; TF32 off for fits.
17. Self-clobbering artifacts → fresh prefix per attempt.
18. Eval cost → baselines once; harvests stream; donor cache.
19. Capacity thrash → type ladder; Vast fallback rule; reconcile-driven monitoring.
20. Vast traps → v2 harness gates (§11.4).
21. Post-hoc tuning → every threshold frozen here; unblind once.
22. Session collapse → eleven chartered sessions; HANDOFF enforced by the check script.
23. Recipe artefacts (SGD inert; 1-epoch CE; bootstrap assert) → AdamW; 2 epochs; no assert in CI loops.
24. "Dose too weak" as a result → scratch-conditional VOID.
25. Redundancy mistaken for damage → isotropic nulls in probe and maps.
26. Unrequested subagents / laptop-tethered chains → audits are the only agents; jobs server-side.
27. Obscurity → plain-language rule; the non-obvious sentence next to each hypothesis; cold-reader
    audit at freeze and at every closeout.
28. A VOID that scores (NaN comparisons all False → 'indeterminate') → every verdict asserts finite inputs (D8).
29. A gate that voids a real result (recipient-head reading as wiring) → wiring is tested with the donor's
    head; the recipient-head number is a result (D2).
30. Sweep points counted as layers → stride-weighted layer coverage (D3).
31. A format-fragile own-skill readout read as 'consumption' → candidate-likelihood O for verdicts; GB
    wired into H_repurchase (D4).
32. A rule with an unreachable middle (H_capacity only via O_lost ≥ 0.5) → per-recipe corner + explicit
    indeterminate band (D5).
33. A statistical plan in prose only → `bh_reject`, `k_shuffle_null`, `permuted_label_void` in code with
    numbers (D6).
34. 'Untouched' that was false at the artifact (rows[5:10] inside C2's full-set n) → 'never used to set a
    threshold or choose a layer' (D7).
35. Cannot-fail nulls (Haar for SUB; precision vs 0.8 when chance is acc_healthy) → unrelated-update
    null; precision vs acc_healthy + 0.15 (D9, D10).
36. **An instrument whose broken output was never characterised** (the blank-image letter read: both models
    scored on a token neither emits; found only when a text-vs-shell parity control was finally run, one
    day after the audit demanded it) → every readout now banks the model's ACTUAL top token and its
    probability beside the scored surface, so "what does this instrument output when it is broken" is
    answered in the artifact rather than argued about later. This is the same failure as C6 (a dictionary
    with FVU 8.6 read as 'features preserved'): an instrument's output taken as a fact about the world
    without asking what the instrument does when it fails.
37. **A validity assert that refused valid data** (deviation D-A, 2026-09-03): `matrix_verdicts.align()`
    demanded a duplicate-free hash list and then paired by hash lookup, blocking every cell banked under
    the old colliding key even when the two arms' hash lists were ELEMENT-WISE IDENTICAL and the pairing
    was therefore unambiguous. → identical ordered lists pair positionally and the record says so
    (`pairing`); the duplicate assert still stands, and still fails loud, on the lookup branch that
    actually needs it. Uniqueness is enforced where it belongs, at build time
    (`matrix_items._assert_unique`), not as a precondition on already-paired data.
38. **A gate calibrated on one regime and generalised to another** (deviation D-B, 2026-09-03): the
    tokenizer gate voided the S family when per-item agreement between the two answer surfaces fell below
    0.90 — a threshold set on the blank-image shell (disagreement 4/57, 1/57). On ctrl-g1 it fired at
    0.74/0.77 while both surfaces returned the SAME accuracy (0.4386/0.4386, 0.4456/0.4491), because a
    model near the floor is guessing and two near-tied surfaces disagree on the items it gets wrong. →
    the gate tests the ESTIMAND it exists to protect — accuracy invariance, `|Δacc| ≤ 0.03` — and per-item
    agreement is a reported diagnostic (overall and split by right/wrong), never a gate. General form:
    a proxy threshold must be validated in the regime it will be applied to, or replaced by a direct test
    of the thing it proxies. Corollary enforced at the same time: verdicts are re-applied from
    `matrix_core` offline in `matrix_verdicts`, never read back from the stamp a GPU job wrote, so a
    corrected rule reaches banked cells without re-buying the compute.

39. **A column whose forward was never stated in the spec is a column nobody checked** (2026-09-03).
    §1.2, §3.2 and §6.5 named the ppl corpus, the window, the BOS protocol and the ratio threshold — and
    never named the CALL the readout makes. So the code ran `model(input_ids=…)`, a *text-only forward of
    a VLM shell*, through the whole design and one full wave of jobs; row 2's before arm banked 18558.6
    against 7.966 bare (2329×) and not one rule fired, the §1.2 flag being one-sided in exactly the
    direction the defect travelled. Enforcement, both parts: (a) the forward is now STATED per row kind
    in §1.2/§3.2/§6.5, banked per record (`forward`), and asserted equal across a row's two arms by the
    job; (b) the check is a GATE, not a diagnostic — `ppl_forward_gate` (§6.5) stamps `VOID-ppl-forward`
    when the same weights read through the shell and read bare disagree by more than 20×. General form:
    a spec that fixes an instrument's inputs, corpus and thresholds but not the call it makes has not
    specified the instrument; and a one-sided rule cannot see a defect travelling in its blind direction,
    so the check that guards it must be two-sided and on the same object.

40. **A rule applied where its own question is not posed** (deviation D-E, 2026-09-03): `format_verdict`
    returned `H_format` whenever ANY of F1-F4 had margin-lost < 0.3. Both hypotheses are explanations OF a
    loss, but the rule never asked whether there was one, so on a benign row - nothing lost under any
    format, therefore every format under the bar - it reported "the loss vanishes under another format"
    VACUOUSLY. It did so on 3a (primary S-lost 0.088 / 0.040), on ctrl-g2 (**-0.278 / -0.145**: the tuned
    model is *better*) and on ctrl-g1 discovery (0.074) - four of seven scored half-rows, every one of
    them a control designed to show no damage. -> `format_verdict` takes the primary letter readout's
    margin lost as a required, `_finite`-asserted input and returns `"N/A: no loss to explain (S-lost =
    X)"` below the minimum, for neither hypothesis and against neither. **The minimum IS the vanish bar,
    `FORMAT_VANISH = 0.3`, now one named constant used in both places: no threshold was added, removed or
    moved - only the rule's DOMAIN OF APPLICABILITY was stated.** The dry-run reaches the branch on the
    measured 3a and ctrl-g2 numbers, on the negative-loss case, on the exact boundary (0.3 still scores,
    and still reaches H_format), and on a NaN primary (raises); `matrix_verdicts` supplies S, the same
    column §1.2 reads the histogram from, and an unscored S is INPUTS-MISSING, never a default. General
    form: **a rule with an unstated premise still answers, in whichever direction its default carries** -
    here toward the elegant reading ("it's only a format artifact") on precisely the rows built to show
    nothing. Every banked row was re-folded offline for zero GPU spend; only the four vacuous verdicts
    changed. Journal 2026-09-03; register D40.
41. **A missing input resolved in the permissive direction** (2026-09-03): `sk_repairable`'s output feeds
    H_stage as `NOT in-context repairable`, and when the S-k pair was unavailable (ctrl-g1: S-0
    VOID-low-margin) `repairable` defaulted to `False` - which can only make H_stage EASIER to claim, the
    program's headline hypothesis, from an absence of evidence. -> `sk_repairable` has its own top-level
    entry per half and the H_stage record carries `sk_conjunct: NOT CHECKED - …` wherever it applies.
    General form: a conjunct's default is a claim; when the input is missing, say so in the record rather
    than resolve it. Register D41.

## 14. References (claim-level check recorded in the journal before any is cited in a result)
CMAP — Prakash et al. 2024 (arXiv 2402.14811); cross-model affine maps — arXiv 2503.04429;
unlearning-depth patching — arXiv 2605.24614; SAE transfer — Kissane et al. 2024; crosscoder
sparsity artifacts — arXiv 2504.02922; WMDP / RMU — arXiv 2403.03218; "unlearning alters
retrieval" — arXiv 2410.06606; Gemma Scope 2 (Dec 2025); Molmo2 (arXiv 2601.10611; VQAv2 86.6 / TextVQA 85.0, Table 6); MolmoAct2 (arXiv 2605.02881);
DeepSeek V4 model cards (HF, read 2026-09-02); Gemma 4 (arXiv 2607.02770).
