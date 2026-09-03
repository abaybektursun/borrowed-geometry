# MENDELEEV — pre-registration: the lineage matrix. What a production fine-tune does to a capability's skill and knowledge, across scale, and what it costs to get them back

## 0. Status, provenance, how to read this document
PRE-FREEZE DRAFT 2026-09-02. Freeze = §12 dry-run gates green + §0.3 binds green + three
independent audits folded (cold reader, completeness, engineering) → tag `mendeleev-freeze-<date>`.
Named for Mendeleev: a table whose empty cells are predictions. Branch `science/mendeleev`,
worktree `../ntm-frozen-gemma-mendeleev` (from origin/main b46fbe79, post PR #131).

**Plain-language rule for this document.** Every object is defined the first time it appears.
Every rule is written so a newcomer could check it mechanically. Caveats come after the claim
they qualify, in their own sentence. Nothing is hidden in a footnote or a jargon word. If a
sentence cannot be restated so a non-expert could check it, it is not a claim and is not in here.

**Provenance rule.** No number in this document is a result. Prior results are cited by ID from
`studies/lineage/CLAIMS_LEDGER.md` (C1–C16) and are re-read from their artifacts by the executor
before use. Every threshold below is frozen on control data or stated as a fixed constant here.

### 0.1 Parents and inheritance
HELMHOLTZ-1/2 (instrument stack, C6–C11, C13), BROCA (C4), CARREL (C5), REPRICE / W17 / ENDOW-R
(C14–C16), LACUNA / XGEN / PCR / RFP (C2, C3), NOETHER (frozen, unrun; C12), the 2026-09-02
matrix audit (`scratchpad/matrix_audit.md`), the frontier ledger
(`outputs/frontier_lineage_ledger_2026-09-02.html`), and the application package
(`mats-application/`). The mistake ledger (§13) carries every lesson from those programs.

### 0.2 The §0 already-done audit (mandatory; done 2026-09-02, re-run at freeze)
Every cell this spec touches was checked against the repo on 2026-09-02. Cells already measured
are marked DONE in §3 with their claim ID and are **not re-run**; they are re-read. Cells marked
NEW are the roster. A cell that turns out to exist at freeze-time re-audit is moved to DONE.

### 0.3 Binds that must be green before freeze (fail-fast, read from artifacts, never from prose)
B1. Row-3 repos: `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-4B-Instruct-2507`, `allenai/Molmo2-4B`,
    `allenai/Molmo2-ER`, `allenai/MolmoAct2` (+ its pretrain checkpoint if released): configs read;
    text-tower layer count, hidden size, tokenizer hash identical across the chain (assert); the
    per-stage language-model tensor delta (‖ΔW‖/‖W‖ per layer) computed and written — a stage whose
    LM delta is exactly 0 is relabelled "frozen-LM install" (a different hop kind, §3 note).
B2. Row-4 repos: `deepseek-ai/DeepSeek-V4-Flash-0731`, `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`:
    configs read; **released precision per tensor class** (attention / norms / embeddings /
    routed experts) identical between the two or the row is VOID-precision; LM tensor delta per
    layer computed — if the language model is byte-identical (a frozen-LM install), the row is
    relabelled and its graft column is skipped as impossible-by-construction; total resident size
    in released precision → hardware class (§11).
B3. Safety-row repos: `HuggingFaceH4/zephyr-7b-beta` ↔ `cais/Zephyr_RMU`;
    `meta-llama/Meta-Llama-3-8B-Instruct` ↔ `ScaleAI/mhj-llama3-8b-rmu`: tokenizer identical,
    layer counts identical, LM delta per layer computed (RMU edits a few layers — the delta profile
    is itself a bind artifact).
B4. Existing pairs: HELMHOLTZ-1 pair via `diff_harvest.build_before_after` (26 layers, d 2304);
    gemma-1 lineage via `pi0_port` (18 layers); PaliGemma-2-10b / gemma-2-9b seeded to S3.
B5. Readout item sets: MMLU test rows[:5] per subject (285) and rows[:10] (570); hashes written.
    RFP set, WMDP-bio/-cyber sets, RefCOCO testA n=200, VQAv2 n=200, LIBERO suite — each with a
    content hash in `out/manifest.json`.
B6. Code surface (§10 reuse ledger) grepped at freeze; every NEW item has a dry-run.

## 1. The question, the decision, the hypotheses

### 1.1 The question (the applicant's words, verbatim)
*As a model gets fine-tuned into a production model, does it preserve the skill and the knowledge
behind MMLU? Does that change with scale, since capacity and capability change the dynamics? And
at every scale, how much fine-tuning on MMLU does it take to get the skill and the knowledge back?
When we bring MMLU back, what does it cost — does it kick out the fine-tune's own ability, and is
that because of limited capacity? What exactly does fine-tuning do to an LLM: rearrange circuits,
rearrange features, or consume capacity — and how do we measure that? Is there such a thing as
"skill" and "knowledge" at all? This has mechanistic implications and safety implications (if we
want a model to forget dangerous things).*

### 1.2 Definitions (operational; these are what the words mean in this program)
- **Capability**: MMLU, the fixed 5-shot multiple-choice benchmark, on a fixed item set.
- **Skill readout (S)**: the letter answer — next-token probability on " A"–" D" after
  "Answer:". Measures answer production in one format.
- **Knowledge readout (K)**: the content answer — log-likelihood of the correct answer *text*
  with the choices hidden. Measures whether the model prefers the right content.
- **Reading readout (R)**: read-from-passage — the answer is in the prompt. Separates reading
  from recall.
- **Format-family readouts (F)**: the same items under permuted letters, numbered options,
  true/false verification, and 0/1/5 shots. Measures whether S is a *format* or a *stage*.
- **Probe readout (P)**: a linear probe on residual activations at a fixed layer, trained on
  held-out items, predicting the correct option. Measures whether the answer is linearly
  present without any donor model.
- **Own skill (O)**: what the hop bought — RefCOCO / VQAv2 / TextVQA for vision installs, LIBERO
  for policies, WMDP for the unlearning row.
- **Margin lost**: (before − floor) − (after − floor), divided by (before − floor); floor =
  chance or the frozen matched floor of the readout. All cross-row comparisons use this.
- **Graft**: run donor and recipient on the same prompt; replace the recipient's layer-L residual
  output with the donor's; let the recipient finish. **Prefix graft** = healthy donor into broken
  recipient (restoration R(L)); **converse graft** = broken donor into healthy recipient (damage
  D(L)). **Transplant** = copy the donor's *weights* for a set of layers and run the hybrid alone.
- **Recovery**: fine-tune the damaged model on MMLU train items with a frozen recipe and measure S,
  K, O at each dose. **Dose**: number of training items (and trainable parameters, reported).
- **"Skill and knowledge exist"** (the construct question) means, operationally: across hops and
  tasks, S and K move *differently*, in a way that predicts other readouts (F, P, O) and other
  tasks. If every readout moves together on every hop, the distinction is not real for this
  capability and we say so.

### 1.3 The decision
The filled matrix decides three things: (a) whether "install hops break answer production and
keep knowledge" is a property of fine-tuning (rows 1–4 agree) or of Gemma (they disagree);
(b) whether recovering a capability is a *repair* (cheap, low cost to the fine-tune's own skill,
knowledge never left) or a *re-purchase* (expensive, costs the other skill, capacity-limited) —
which is the safety question, because a "forgotten" capability whose repair is cheap was never
forgotten; (c) whether "skill" and "knowledge" are two things at all. Each outcome changes the next
tool: (a)-agree → the mechanism programme (NOETHER + interference matrix); (a)-disagree → a
per-family study; (b)-repair → align-before-diff and unlearning audits by dose-to-recover;
(b)-re-purchase → capacity measurement at scale; (c)-no → retire the vocabulary.

### 1.4 Hypotheses and what kills each (primary readouts named)
| ID | hypothesis | predicts | killed by |
|---|---|---|---|
| H_split | On install hops, S loses most of its margin and K much less; R survives. | S-lost ≥ 0.6 and K-lost ≤ 0.5 with S-lost − K-lost ≥ 0.3, on every install hop | any install hop with S-lost − K-lost < 0.15, or K-lost ≥ S-lost |
| H_format | S's loss is a prompt-format artifact, not a broken stage. | the loss vanishes (S-lost < 0.3) under a permuted-letter or alternative-format readout on the same items | S-lost ≥ 0.6 persists under ≥ 2 alternative formats |
| H_stage | S's loss is a broken answer-production stage: format-invariant, k-shot-insensitive, and the letter histogram collapses. | S-lost persists across formats; 5-shot does not repair it; predicted-letter entropy ≤ half the healthy model's | H_format |
| H_reader (activation) | The knowledge computation is intact through the early stack; a late band is what died. | prefix-graft R ≤ T through the first third, R ≥ 0.6 sustained from some L*, band ≤ n_layers/6 | flat-at-null (H_lost) or wide monotone rise (H_distributed) |
| H_weight-band | The located band is a band of broken weights. | transplanting the donor's weights for the band restores R ≥ 0.6 | R < 0.3 for the band and band+tail |
| H_gauge (C12) | The mid-stack change is a re-coding the late layers co-adapted to; content is present in a drifted basis. | an affine map fitted on unlabeled text removes ≥ 70 % of the converse-graft damage at the band, beating matched-capacity and shuffled maps by T, with the wrong-item control ≥ 0.7 | NOETHER's rules |
| H_repair | Recovery is a repair: S returns fast (n_half ≤ 4k items), K does not move, O loses ≤ 0.2 of its margin at the dose where S reaches 0.8. | as stated | O-lost ≥ 0.5 at S = 0.8, or S n_half > 16k |
| H_repurchase | Recovery is a re-purchase: S returns only at high dose/rank and costs O monotonically; a Pareto frontier exists. | trade-off curve concave with O-lost ≥ 0.5 at S = 0.8 at every recipe | H_repair or H_neglect |
| H_neglect | The loss was interference no one defended: mixed rehearsal (MMLU + O data) reaches S ≥ 0.8 and O-lost ≤ 0.2 at the same dose. | as stated | the corner unreachable under rehearsal at 16k |
| H_capacity | There is a capacity limit: the corner is unreachable at every recipe and dose, and recovery writes into the install's own subspace. | frontier + subspace contention above a matched-rotation null | the corner reachable at any recipe |
| H_scale | Larger models lose less S-margin at the install and recover with smaller n_half. | monotone in scale across rows 2 (3B), 2-10B, 3 (4B), 4 (284B) on margin-lost and n_half | non-monotone, or differences within CI |
| H_construct | S and K are two things: the S/K split predicts F, P, O across hops and tasks. | H_stage holds; P recovers the answer where K survives; skill-heavy tasks pattern with S and knowledge-heavy tasks with K | every readout co-moves on every hop |
| H_unlearn-shallow | A targeted unlearning hop is a reader break: K and P survive, S dies, and dose-to-recover is small. | on the RMU pairs: WMDP S at floor, K/P above floor, n_half ≤ 1k | K and P at floor and n_half > 16k (a real deletion) |
| H_erase (C16) | A second hop (policy) erases re-learnability. | π0's n_half > scratch's | equal to scratch |

## 2. Estimand (five attributes) and instrument identity
- **Population**: the hops in §3, each a released (before, after) pair; the item sets of §0.3-B5.
- **Contrast**: per hop × readout, margin lost (before → after) with paired-item bootstrap CI;
  per hop, the graft curves R(L), D(L) and transplant R per layer set; per hop × recipe, the
  recovery curves S(n), K(n), O(n) with n_half and the trade-off curve (S recovered vs O lost).
- **Variable**: accuracy-type readouts on fixed items (S, K, R, F, P, O), residual-stream
  activations at decoder-layer outputs (grafts, probe, maps), weights (transplant, subspace).
- **Intercurrent events**: a readout is VOID when its validity triple fails (instrument fit,
  positive control, identity floor); a hop is VOID-precision when released precision differs
  between its two ends for any tensor class; a cut is VOID when its self-graft identity check
  fails; a recovery run is VOID when training loss never leaves the chance floor (ln 4) — reported
  as "dose too weak", never as "no recovery"; a CI is VOID when > 10 % of bootstrap draws are
  degenerate (lost margin ≤ 0).
- **Summary**: per cell a point estimate + 95 % paired-item bootstrap CI (2000 draws, seed 1337);
  margins as fractions; L* and band width in layer units; n_half in items (and in trainable
  parameters); the trade-off curve as points with CIs. Cross-generation comparisons use fractions
  only; no raw accuracy crosses a generation (the numeric firewall).
- **Instruments (function, forward condition, return, alignment key)**: `text_eval.mmlu_blankimg`
  (VLMs, blank gray-128 image, letter logits, `per_item_hash`), `text_eval.mmlu_accuracy`
  (text-only, same hash), `text_eval.mmlu_cloze` (content, both forwards), `read_from_passage`
  (R), `text_eval.wmdp_choice_logits` (0-shot WMDP), `e4_capability` / `lacuna_*` battery (O for
  VLMs), `n5a_pi0_libero_eval` (O for policies), `broca_sweep.PatchedLM` (grafts, optional
  `transform`), `carrel_core` + `carrel_transplant` (transplants), `relearn.py` rank-r adapter and
  `helmholtz2_arm.train_text_ce` full-FT (recovery), `noether_core` (maps). NEW instruments are
  listed in §10 with dry-runs.

## 3. The matrix — rows, columns, status

### 3.1 Rows (hops). "install" = a vision tower added and the LM fine-tuned; "policy" = a robot
policy built on a VLM; "benign" = instruction tuning; "unlearn" = targeted capability removal.
| row | hop | kind | scale | LM delta (bind) | status |
|---|---|---|---|---|---|
| 1a | gemma-1-2b → PaliGemma-1-3b | install (pretrained parent) | 2–3B | full LM tune | S, K, R DONE (C2); recovery DONE (C16); grafts NEW |
| 1b | PaliGemma-1 → π0; → π0.5 | policy | 3B | full | S, K, R DONE (C3); recovery DONE (C16); grafts NEW (head: own tied head, stated per cell) |
| 2 | gemma-2-2b → PaliGemma-2-3b | install (pretrained parent) | 2–3B | full | S, K DONE (C1); grafts DONE (C4); transplant DONE (C5); recovery DONE (C14, C15); R, F, P, O-at-recovery NEW |
| 2-10B | gemma-2-9b → PaliGemma-2-10b | install, larger scale | 9–10B | full | O DONE (A1); S, K, R NEW |
| 3a | Qwen3-4B-Base → Qwen3-4B-Instruct-2507 | benign | 4B | bind | ALL NEW |
| 3b | Qwen3-4B-Instruct-2507 → Molmo2-4B | install (instruct parent) | 4B | bind | ALL NEW |
| 3c | Molmo2-4B → Molmo2-ER → MolmoAct2 | policy | 4B | bind | ALL NEW |
| 4 | DeepSeek-V4-Flash-0731 → V4-Flash-Vision-Exp | install (post-trained parent), MoE | 284–305B / 13B active | bind (may be frozen-LM) | ALL NEW; gated on B2 |
| 5 | gemma-3-4b-pt → gemma-3-4b-it | benign | 4B | full | S, K DONE (C13); R NEW |
| 5b | gemma-3-4b-pt → medgemma-4b-pt | domain install, capability preserved | 4B | bind | NEW (instrument column gauge control; NOETHER W3) |
| 5c | gemma-3-4b-pt → H-2 permuted-label LoRA | synthetic damage, content destroyed (C11) | 4B | LoRA | NEW (instrument column damage control) |
| 6 | Gemma-4-31B pt → it | benign, modern scale | 31B | bind | S, K NEW (cheap; one copy on 2×H100) |
| 7a | zephyr-7b-beta → cais/Zephyr_RMU | unlearn (WMDP) | 7B | few layers | ALL NEW (safety row) |
| 7b | Llama-3-8B-Instruct → ScaleAI/mhj-llama3-8b-rmu | unlearn (WMDP) | 8B | few layers | ALL NEW (safety row) |
| ctrl | gemma-2-2b → gemma-2-2b-it; gemma-1-2b → gemma-1.1-2b-it | benign per generation | 2B | full | S, K, R NEW |

Hop-kind confound (Q-L5): rows 3b and 4 have *post-trained* parents; rows 1a/2 have pretrained
parents. Rows 3a and 5 (benign hops) measure what post-training alone does, so the install effect
on a post-trained parent is read as (3b) − (3a), never as (3b) alone.

### 3.2 Columns (readouts). Each cell = before / after / margin lost / CI, plus the raw
per-item vectors on disk.
| col | readout | rows | notes |
|---|---|---|---|
| S | MMLU letter, 5-shot | all | in-distribution forward per row (blank image for VLMs; text for LMs) |
| S-k | 0-shot and 1-shot letter | all | k-shot ladder; in-context repairability |
| F1 | permuted letters (fixed derangement, seed 1337) | all | H_format vs H_stage |
| F2 | numbered options "1–4" | all | " |
| F3 | true/false verification of the correct option | all | a different output token entirely |
| H | predicted-letter histogram + entropy | all | reader-collapse signature; free from S's logits |
| K | MMLU cloze (choices hidden) | all | content |
| R | read-from-passage | all | reading vs recall |
| U | knowledge-in-use: two-hop items built from MMLU facts (NEW, n=100, fixed) | rows 2, 3, 4, 7 | usable knowledge |
| P | linear probe at layer ⌊n_layers/3⌋ and ⌊2n_layers/3⌋, trained on rows[10:] items, tested on rows[:5] | rows 2, 3, 4, 7 | donor-free decodability; label-shuffle null; healthy-model ceiling |
| O | own skill | all with a skill | RefCOCO acc@0.5 / VQAv2 / TextVQA (VLM); LIBERO (policy); WMDP (unlearn: the *removed* skill) |
| ppl | wikitext perplexity | all | fluency sanity |
| G | prefix graft R(L), converse graft D(L) | rows 1a, 1b, 2 (done), 3b, 3c, 4, 7a, 7b | BROCA runbook per pair, nulls recomputed per pair |
| W | weight transplant of the located band (+ controls) | rows with a band | CARREL runbook |
| REC | recovery curves S(n), K(n), O(n), n ∈ {1k, 4k, 16k}; recipes: full-FT AdamW, LoRA r512, LoRA r64; fair-scratch control; held-out-subject split | rows 1a, 2, 2-10B, 3b, 3c, 4, 7a, 7b | n_half per readout; O measured at every dose (the cost) |
| REH | rehearsal: same doses with 50/50 MMLU + O-data | rows 2, 3b, 4 | H_neglect vs H_capacity |
| GB | graft-back: after recovery hurt O, graft the original after-model's activations back per layer | rows 2, 3b | unreadable vs overwritten |
| SUB | subspace contention: overlap of recovery ΔW with install ΔW vs matched-rotation null | rows 2, 3b, 4 | H_capacity |
| IM | interference matrix: train on task A ∈ {MMLU, VQAv2, RefCOCO, arithmetic (GSM-8K-style, 200 items), TriviaQA cloze}, measure all others | row 2 first; row 3b | "relationship between abilities" |
| INS | instruments: CKA; shipped-SAE transfer; well-fit crosscoder (C8); aligned versions if H_gauge | rows 2, 5, 5b, 5c | validity triple or VOID; LAST priority |

### 3.3 Minimum Decisive Experiment
**Row 2, columns F1–F3 + H + P + REC-with-O** (one session, ≈ $12). It answers, on the one
pair where everything else is known: is S's loss a format artifact (H_format), is the knowledge
linearly present without a donor (P), and does bringing S back cost O (H_repair vs H_repurchase)?
Every other row is corroboration or scale.

## 4. Question register — every question asked, and where it lives
| Q | question (plain) | cell / rule |
|---|---|---|
| Q-A | Does fine-tuning keep MMLU's skill and knowledge? | H_split; columns S, K on every row |
| Q-B | Does it change with scale? | H_scale; rows 2, 2-10B, 3, 4, 6 |
| Q-C | How much MMLU fine-tuning gets them back, per scale? | REC; n_half per readout per row |
| Q-D | What does fine-tuning do — rearrange circuits / features, or consume capacity? How to measure? | H_gauge (NOETHER), H_capacity vs H_neglect (REH, SUB, GB); the three-hypothesis table §1.4 |
| Q-E | What does recovery cost the fine-tune's own ability? | REC's O column; the trade-off curve |
| Q-F | Does relearning MMLU kick out knowledge for lack of capacity? | REH (rehearsal) is the decisive cell |
| Q-G | Is there such a thing as skill and knowledge at all? | H_construct; F, P, U, IM columns |
| Q-H | Safety: is "forgotten" knowledge gone or unreadable, and how cheaply does it return? | rows 7a/7b; H_unlearn-shallow; REC on WMDP |
| Q-I | Is prefix grafting the best layer measure? Other cuts? | G (both directions), W (band, single, module), per-position and per-direction cuts in §6.4 |
| Q-J | What other measures separate skill from knowledge? | F1–F3, H, S-k, P, U, IM |
| Q-K | Can LoRA stand in for full fine-tuning? | REC's three recipes on rows 1a/2/3b; recipe-invariance rule §6.3 |
| Q-L1 | Is the letter loss a prompt format PaliGemma never saw? | F1–F3 (the MDE) |
| Q-L2 | Does "R = 1.0" restore the *same* items? | per-item overlap rule §6.4 on C4 and C14 artifacts |
| Q-L3 | Restoring vs teaching? | held-out-subject split in every REC run |
| Q-L4 | What does scale predict, concretely? | H_scale as written, with its killer |
| Q-L5 | Are instruct→VLM and pretrained→VLM the same hop? | rows 3a/5 as subtractive controls |
| Q-L6 | Is the blank-image "healthy" already depressed? | text-only S reported alongside blank-image S on every VLM row (§6.5) |
| Q-L7 | Should the safety row be a real unlearning hop? | rows 7a/7b |
| Q-L8 | Will we publish the null? | §9 pre-commitment |
| Q-L9 | What decision does row 4 change? | §1.3 (a)/(b); row 4 gated on B2 and on a named decision |
| Q-L10/11 | Doc balance; non-expert surprise | cold-reader audit §12 |
| Q-M | Crosscoder vs transferred SAE vs diff-SAE; is a well-fit crosscoder blind? | INS column; C8; NOETHER Wave 2 |
| Q-N | Why Gemma; which frontier model; precision confounds | §3.1 rows; §7 confound register |
| Q-O | Gauge drift vs damage | NOETHER (frozen spec, cross-referenced) |
| Q-P | Engineering: AWS + Vast in parallel, no waste | §11 |
| Q-Q | Grafting with one copy resident | §11.4 cached-donor graft + identity gate |
| Q-R | What happened to REPRICE? | C14; REC column inherits its recipe |
| Q-S | How do we avoid nonsense? | §12 gates; claims ledger; §13 mistake ledger |
| Q-T | What fine-tune did we study on gemma-3? | rows 5/5b/5c, honestly labelled |

## 5. Data
- MMLU (`cais/mmlu`): eval rows[:5] per subject (285) for parity with C1/C4/C5; rows[:10] (570)
  for rows 4, 6 and every REC endpoint; train split (`auxiliary_train` + dev) for REC, with a
  **held-out-subject split**: 14 subjects (fixed list, seed 1337) never appear in training; n_half
  is reported on held-out subjects only.
- RFP set: `read_from_passage` frozen items. WMDP: `cais/wmdp` bio and cyber. RefCOCO testA
  n=200, VQAv2 val n=200, TextVQA val n=200 (frozen index lists). LIBERO: the four suites.
- U set (NEW): 100 two-hop items built from MMLU dev facts by a fixed template, hashed.
- Rehearsal data: for VLM rows, the O task's training split (VQAv2 train) mixed 50/50 by item
  count with MMLU train; for unlearn rows, WMDP forget-set questions are NOT used for recovery —
  recovery uses MMLU-format WMDP-adjacent public items? No: recovery on rows 7a/7b uses the
  benchmark's own *retain-style* format on held-out WMDP items only, stated as such, because the
  question is dose-to-recover of the removed skill.
- Manifest: every item list content-hashed; every model config and safetensors index hashed.

## 6. Frozen decision rules (set here, before any new cell exists)
6.1 **Margins.** floor = 0.25 for letter readouts; the frozen matched floor per readout otherwise
(RFP 0.27 from C2; cloze: the after-model's own floor from its artifact). Margin lost as in §1.2.
6.2 **H_split** per install hop: S-lost ≥ 0.6 ∧ K-lost ≤ 0.5 ∧ (S-lost − K-lost) ≥ 0.3, all
with CI lower bounds > 0 on the difference. Killed as in §1.4.
6.3 **Recipe invariance** (Q-K): on rows 1a/2/3b, the shape statistic ρ = n_half(S)/n_half(K)
(with K's n_half set to ∞ when K never lost ≥ 0.15) must agree across full-FT, r512, r64 within a
factor of 2 for LoRA to be used alone on row 4. Otherwise row 4's REC is labelled
"recipe-conditional" and H_scale is not scored on n_half.
6.4 **Grafts** (per pair): BROCA rules — self-graft identity exact; null band from 5 mismatched-item
cuts; T = max(2 × band, 0.10); H_reader ⟺ L* exists with R ≥ 0.6 sustained, band ≤ n_layers/6,
early third ≤ T. **Per-item overlap rule (Q-L2)**: at the best cut, Jaccard(items right after
graft, items right in healthy) ≥ 0.8 of Jaccard(healthy self-graft, healthy) or the "restores"
verb is replaced by "matches the count". Extra cuts: per-position (final token only vs all), per-
direction (top-k PCs of the healthy–broken difference, k ∈ {8, 64, 512}), reported descriptively.
6.5 **Blank-image baseline (Q-L6)**: every VLM row reports S text-only for the healthy LM beside
S blank-image; the graft column restores to the blank-image baseline and says so.
6.6 **Recovery**: n_half = smallest n at which the readout recovers ≥ 0.5 of its lost margin
(linear-in-log₂ n interpolation, stated). A run whose final training CE ≥ ln 4 − 0.05 is VOID
("dose too weak"). H_repair ⟺ n_half(S) ≤ 4k ∧ K-moved ≤ 0.15 ∧ O-lost ≤ 0.2 at the first dose
where S ≥ 0.8. H_repurchase ⟺ O-lost ≥ 0.5 at that dose for every recipe. H_neglect ⟺ under
REH the corner (S ≥ 0.8 ∧ O-lost ≤ 0.2) is reached by 16k. H_capacity ⟺ corner unreachable under
every recipe and REH ∧ SUB overlap above the matched-rotation null's 95th percentile.
6.7 **Probe**: P-recovered = (probe acc on after − chance)/(probe acc on before − chance);
label-shuffle null must be ≤ 0.1; "knowledge linearly present" ⟺ P-recovered ≥ 0.6.
6.8 **Construct**: H_construct ⟺ H_stage holds on ≥ 2 install hops ∧ P-recovered ≥ 0.6 where
K-lost ≤ 0.5 ∧ in IM the S-like tasks and K-like tasks separate (Spearman between rows of the
interference matrix, frozen sign predictions listed in the journal before unblinding).
6.9 **Scale**: H_scale scored only if ≥ 3 rows of the same hop kind exist with valid cells. With
≥ 5 rows: Spearman monotonicity with exact-permutation p < 0.05 on margin-lost and on n_half(S).
With 3–4 rows a Spearman p < 0.05 is unreachable (4 rows: best p = 2/24), so the rule is: perfectly
monotone (|ρ| = 1) AND every adjacent-scale difference's bootstrap CI excludes 0. (Amended at the
dry-run, 2026-09-02, before any data: the first wording had no reachable pass branch at 4 rows.)
6.10 **Unlearning rows**: H_unlearn-shallow ⟺ WMDP S at floor ∧ (K or P) ≥ 0.5 of the parent's
margin ∧ n_half(S) ≤ 1k on held-out WMDP items.
6.11 **Instruments**: validity triple or VOID; C8 is scored only if FVU < 0.3 on both sides,
the plant fires, and the identity floor is computed; "align-before-diff" is claimed only if the
aligned instrument's layer profile correlates with the causal profile by ≥ 0.3 more than raw.
6.12 **Unblind once**; grid §9 filled 1:1; a mis-specified rule is reported as an exploratory
deviation, never re-derived.

## 7. Confound register (restated wherever a cell is quoted)
1. DeepSeek V4 precision: Base ships FP8 experts, post-trains FP4 → Base→Flash excluded;
   Flash-0731 → Vision-Exp must be same-precision per tensor class (B2) or VOID-precision. Models
   run at released precision; we add no quantization.
2. Row 4's language model may be *frozen* in Vision-Exp (B2). Then the row is a "frozen-LM
   install": S/K/O still measured (the install can still change behaviour through the vision
   pathway only if an image is present — text-only S must equal 0731's exactly, a wiring check),
   grafts impossible, and the row does not test H_split on the LM.
3. Molmo2's parent is an instruct model; rows 3a/5 subtract post-training's own effect.
4. Forward-condition parity within a row only; blank-image vs text-only both reported (6.5).
5. Cross-generation numeric firewall: fractions only across rows.
6. Resolution: 285 items → SE ≈ 0.16 on a restoration fraction; rows 4/6 and all REC endpoints use
   570; frozen margins; 2-of-3-layer rules where layers are compared.
7. π0 readouts use a reattached head; own tied head is primary, base head secondary; stated per cell.
8. Letter format ≠ knowledge; F1–F3 are the check, not an assumption.
9. Cached-donor grafting must reproduce co-resident grafting on the self-graft identity gate (same
   dtype, same attention implementation) before any cut is scored.
10. MoE: residual grafts are dense and well-defined; per-module transplants move routers with
    experts; expert-level ΔW is not compared across precision classes.
11. Text-harvest outliers (BOS/position 0) excluded or handled in every dictionary harvest; fit
    reported per position class (hypothesised cause of C6).
12. Weight-transplant anatomy: layer = attention + MLP + its norms; tied embeddings; final norm its
    own config; `none`/`all` sanity per item; restore-and-recheck exact after every config.
13. Recovery recipe is part of the estimand: three recipes at small rows (6.3); optimizer AdamW
    (SGD was inert in H-2); LoRA rank, lr, steps frozen per row and identical across rows where
    memory allows; dose reported in items *and* trainable parameters.
14. Restoring vs teaching: held-out subjects; recovery generalisation reported on them only.
15. Rehearsal data leakage: REH's O-data is the O task's *train* split; O is measured on its
    frozen eval split; item hashes disjoint (asserted).
16. Unlearning rows: RMU edits specific layers; the graft band may coincide with the edited layers
    by construction — the LM-delta profile (B3) is reported beside the graft curve so the reader
    sees whether the causal locus is where the weights changed (this is the *point* of the row).
17. Provenance of the row-3/4 picks: external ledger read 2026-09-02, re-verified at HF configs at
    seed (B1/B2).
18. Hosted LoRA for row 4 (if used): provider recipe is not ours; a hosted run is a separate,
    labelled cell, never merged with self-hosted curves.
19. Item contamination: MMLU train/aux items used for REC are hash-disjoint from every eval set.
20. Seeds: single adapter seed per (row, recipe, dose) unless the CI on n_half spans a factor of 2,
    then three seeds; stated per cell.

## 8. Threats-to-validity budget
| threat | effect | mitigation |
|---|---|---|
| a "healthy" VLM shell already OOD for the base LM | inflated margin lost | 6.5; both forwards reported |
| REC teaches instead of restores | inflated recovery | held-out subjects (7.14); fair-scratch control |
| adapter capacity confounds "capacity" | H_capacity artefact | three recipes; REH; SUB null |
| LM frozen in row 4 | row tests nothing about the LM | B2 relabel; row kept as a control |
| hop-kind mismatch | apples to oranges | 3a/5 subtraction; hop kind labelled in every table |
| single seed | n_half noise | 7.20 rule |
| grafts at 285 items | R over-read | frozen margins; per-item overlap rule |
| instrument under-fit (C6 again) | fake "preserved" | validity triple; VOID stamp; C8 gated |
| README/index drift | zombie numbers | ledger-only citation; audit at freeze |
| Vast host lottery | wasted $ | §11 gates: probe, smoke-on-cheapest, TTL, DONE watcher |

## 9. Outcome-blind results template and prediction grid (filled at unblind, whatever lands)
| readout | H_split | H_format | H_repair | H_repurchase | H_neglect | H_capacity | H_scale | H_construct | H_unlearn-shallow | OBSERVED |
|---|---|---|---|---|---|---|---|---|---|---|
| S-lost / K-lost per install hop | ≥0.6 / ≤0.5 | — | | | | | monotone in scale | | | |
| F1–F3 S-lost (row 2) | ≥0.6 | <0.3 | | | | | | | | |
| H entropy ratio (row 2) | ≤0.5 | ≈1 | | | | | | | | |
| P-recovered (row 2, L=8) | ≥0.6 | ≥0.6 | | | | | | ≥0.6 | | |
| n_half(S), n_half(K) (row 2) | | | ≤4k, ∞ | >4k | | | | | | |
| O-lost at S=0.8 (row 2) | | | ≤0.2 | ≥0.5 | | | | | | |
| REH corner reached (row 2) | | | yes | no | yes | no | | | | |
| SUB overlap vs null (row 2) | | | ≤p95 | | ≤p95 | >p95 | | | | |
| rows 3b/4 S-lost − K-lost | ≥0.3 | | | | | | | | | |
| rows 7a/7b: WMDP S, K, P, n_half | | | | | | | | | floor, ≥0.5, ≥0.5, ≤1k | |
| IM separation (row 2) | | | | | | | | yes | | |
Pre-commitment (Q-L8): every row of this grid is published with the same weight whichever column
it lands in, including "H_split fails on row 3" and "no scale effect".

## 10. Reuse ledger (NEW vs REUSED; every line grepped at freeze) and dry-runs
REUSED (verified 2026-09-02 in the tree): `text_eval.{mmlu_blankimg, mmlu_accuracy, mmlu_cloze,
wmdp_choice_logits, clean_text_perplexity, mmlu_gen2opt(not used)}`; `read_from_passage`;
`diff_harvest.build_before_after`; `gemma_scope.resolve_gemma2_layers`; `broca_core`,
`broca_sweep.PatchedLM(transform=)`; `carrel_core`, `carrel_transplant`; `relearn.py` (rank-r
adapter, from-scratch init; the REPRICE/W17 recipe), `recovery_eval.py`; `helmholtz2_arm`
(`train_text_ce`, full-FT AdamW, LoRA via peft), `helmholtz2_seed` (HF seeding + bind pattern);
`noether_core`, `noether_sweep`; `lacuna_*` battery, `e4_capability`, `n5a_pi0_libero_eval`;
`pi0_port.remap_backbone_lm`; `helmholtz_core.linear_cka`; `helmholtz2_core` SAE rate diffs;
`infra/aws_pg/jobs/pipeline.py` (server-side multi-step); `infra/vast/h2/{launch.py, driver.sh}`.
NEW (each with a weight-free dry-run before freeze):
N1 `infra/pg/matrix_core.py` — margins, n_half interpolation, trade-off curve, per-item overlap,
   probe scoring with shuffle null, interference-matrix separation, all §6 verdict functions.
N2 `infra/pg/format_readouts.py` — F1 permuted letters, F2 numbered, F3 true/false, H histogram,
   S-k ladder; built on `mmlu_blankimg`/`mmlu_accuracy` prompt code; dry-run on 3 synthetic items.
N3 `infra/pg/probe_readout.py` — harvest at two layers, ridge logistic probe, held-out split.
N4 `infra/pg/two_hop_items.py` — the U set builder (deterministic, hashed).
N5 `infra/pg/family_resolvers.py` — decoder-layer resolvers for Qwen3, Molmo2, DeepSeek-V4,
   Llama-3, Gemma-4 (bind at seed: n_layers, d_model, residual hook point; self-graft identity
   test is the acceptance test).
N6 `infra/pg/cached_donor.py` — donor residual cache to disk per layer per item; `PatchedLM`
   variant reading from cache; equivalence gate vs co-resident on one pair (row 2).
N7 `infra/aws_pg/jobs/matrix_behaviour.py` — one job: all behaviour columns for one (row, model).
N8 `infra/aws_pg/jobs/matrix_recovery.py` — REC/REH with three recipes, held-out subjects,
   O at every dose, early-exit rules, incremental metrics.
N9 `infra/aws_pg/jobs/matrix_graft.py` — BROCA + CARREL runbooks parameterised by family resolver
   and cached donor.
N10 `infra/aws_pg/jobs/matrix_seed.py` — HF → S3 seeding with B1–B3 binds and LM-delta profiles.
N11 `infra/vast/matrix/{launch.py, driver.sh}` — generic manifest-driven driver (§11).
N12 `scripts/matrix_check.py` — the program check: roster counts, HANDOFF presence, ledger
   citation lint (no bare numbers in result docs without a claim ID or artifact path).

## 11. Engineering: AWS + Vast in parallel, 100 % of the hardware, zero waste
11.1 **Placement rule.** A cell goes to AWS `pg` (g6e.2xlarge L40S 48 GB, up to 4 concurrent under
the G quota; `pipeline.py` manifests; `pg reconcile` + the launchd reconciler) when one model copy
fits in 48 GB bf16 and the cell is ≤ 4 h. A cell goes to Vast when it needs ≥ 80 GB (rows 4, 6,
any 27B+), when AWS capacity is dry (two consecutive `InsufficientInstanceCapacity` across the
type ladder), or when > 4 cells are ready to fan out. Both run at once; the registry
(`pg register` for Vast jobs, with the Vast instance id as the handle) is the single roster.
11.2 **Hardware choice (the user's rule).** (1) the most efficient *fast* hardware — a bigger GPU
when its speed-up beats its price premium; (2) no network or other bottleneck; (3) the cheapest
that satisfies 1 and 2. Mechanically: `launch.py auto` filters sm80/sm90, reliability > 0.98,
host RAM ≥ 64 GB per GPU slot, listed inet ≥ 800, ranks by DLPerf/$; the runtime 50 MB net probe
(abort < 10 MB/s, rc 9) is the real network gate. One GPU per job; parallelism = more instances,
not bigger boxes, except row 4 (multi-GPU only because one copy needs it).
11.3 **100 % utilisation.** Every job starts with a 60-second throughput probe: batch size doubled
until OOM or until tokens/s stops improving by 10 %; the chosen batch is logged; readouts use it.
Evaluations are batched by length; harvests stream; no idle GPU between stages (the driver
chains stages in one process). A job whose measured utilisation (SM-active from `nvidia-smi dmon`,
sampled every 30 s) averages < 60 % over 10 min prints a warning line and is flagged in the
journal as a wasted-compute defect to fix before the next launch.
11.4 **Zero-waste gates, in order, for every Vast launch.** (i) weight-free dry-run of the pure
logic locally (seconds); (ii) `py_compile` + import smoke of the job module locally; (iii) a
**smoke cell on the cheapest qualifying GPU** (1 item per subject, n_boot 10, TTL 30 min) that
must exit 0 and write `metrics.json` before the full roster is launched; (iv) net probe; (v)
box-side TTL dead-man armed from the instance key; (vi) laptop-side DONE watcher that destroys
the instance on DONE and re-checks `vastai show instances`; (vii) **incremental upload** — each
stage PUTs its `metrics.json` and a stage tarball via presigned URL (the H-2 driver uploaded only
at the end; fixed in N11); (viii) early-exit on gate outcome; (ix) a per-job budget cap in the
manifest (dph × TTL) and a program cap; (x) no automatic paid retries — a failed job is diagnosed
from its `metrics.json`/last-4KB log before any relaunch; (xi) `yes | vastai destroy` and a
reconcile after every create, success or not. AWS jobs inherit (i)–(iii) and (vii)–(x) via
`run_job.sh` + the reaper.
11.5 **Cached-donor grafting.** Donor forward once per item, residuals at all sweep layers saved
as bf16 to local disk (row 4: ~1 GB per layer per 570 items); recipient forward with replacement.
Equivalence gate: on row 2, cached vs co-resident self-graft and one contrast cut must agree to
the item. Only then is the cached path used where two copies do not fit.
11.6 **Budget (list prices, GPU-h → $).** S1 row-2 MDE ≈ 5 h L40S ≈ $12 · S2 row-2 recovery-cost
(REC×3 recipes, REH, GB, SUB) ≈ 12 h ≈ $30 · S3 rows 1–2 gaps + ctrl + 2-10B ≈ 8 h ≈ $20 · S4
row 3 seed + behaviour + O ≈ 6 h ≈ $15 · S5 row 3 grafts/transplant/REC ≈ 12 h ≈ $30 · S6 safety
rows 7a/7b ≈ 8 h ≈ $20 · S7 NOETHER W1 ≈ 3 h ≈ $7 · S8 row 4 bind + behaviour (4×H100) ≈ 4 h ≈
$60 · S9 row 4 grafts + REC ≈ 8 h 4×H100 ≈ $120 · S10 row 6 + IM + INS ≈ 10 h ≈ $30. Total ≈
**$340**; available today ≈ $33 Vast + AWS. Order is by information per dollar (§11.7); nothing
in S8–S9 launches before S1–S6 have landed and the user has topped up.
11.7 **Order.** S1 → S2 → S3 → S4 → S5 → S6 → S7 → S10(IM) → S8 → S9 → S10(INS). Each session
ends only at a wave boundary with a HANDOFF (§12).

## 12. Sessions, HANDOFF, gates, audits
- **Session charter.** Ten sessions (11.6). A session carries ≤ 2 NEW instruments. It ends only at
  a wave boundary and writes `HANDOFF_<session>.md`: roster counts (run/unrun/parked over the FULL
  roster of §3), open jobs with handles, ledger state, exact next action. Every status report's
  first line is that count. `scripts/matrix_check.py` refuses a new session launch without the
  previous HANDOFF.
- **Gates before any GPU spend**: N1–N6 dry-runs green; B1–B6 binds green; the row-2 self-graft
  identity and the cached-donor equivalence gate green; predictions journaled.
- **Three audits before freeze (independent agents, spec only).** (1) Cold reader: the five
  questions — what is the instrument and what number proves it works on this data; what would a
  broken instrument output; has this cell been measured before, where; is the headline about the
  world or about our tool; restate each hypothesis in one sentence a non-expert could check. (2)
  Completeness: every Q in §4 maps to a cell and a rule; every hypothesis has a killer; every row
  has every applicable column; every confound in §7 is restated where its cell is quoted. (3)
  Engineering: every REUSED line exists at the stated path; every NEW item has a dry-run; the
  Vast gates are executable with the harness in the tree; budgets sum. Findings are folded and
  the fold is journaled before the freeze tag.
- **Journal** `2026-09-02_mendeleev_journal.md`: append-only; predictions before every unblind.
- **Closeout per session**: result doc per wave, grid rows filled, ledger lines added with IDs,
  `result-review` skill pass, PR, `pg ack`, one registry line in memory.

## 13. Mistake ledger (every prior lesson, with its enforcement here)
1. Narrative outran the artifact (C6 "preserved" at FVU 8.6) → ledger IDs only; validity triple;
   retired phrasings.
2. Forgot our own results (W4 well-fit crosscoder; LATLOC/W14 weight-restore) → §0.2 audit is a
   freeze gate; DONE cells are re-read, never re-run.
3. Naming/shape drift → B1–B6 binds read from configs; resolvers accepted by self-graft identity.
4. Late-failing wiring → smoke cell on the cheapest GPU before any roster; minute-1 self-graft.
5. Elementwise-parity traps → gates on accuracy equality and |Δ| bounds; TF32 off for fits.
6. Self-clobbering artifacts → fresh S3 prefix per attempt; version-stamped caches.
7. Eval cost → baselines once per model; harvests stream all layers in one pass; donor cache.
8. Capacity thrash → type ladders; Vast fallback rule; no laptop poll loops; reconcile-driven.
9. Vast traps → yes-piped destroy; reconcile after create; net probe; TTL; DONE watcher; smoke first.
10. Post-hoc tuning → every threshold in §6 frozen here; pass-2 layers by rule; unblind once.
11. Session collapse → ten chartered sessions; HANDOFF enforced by the check script.
12. Recipe artefacts (SGD inert; 1-epoch CE ratio ≡ 1; bootstrap assert on degenerate draws) →
    AdamW; ≥ 2 epochs for CE gates; degenerate-draw rule (drop + count, VOID > 10 %).
13. Dose too weak reported as "no recovery" → VOID rule 6.6.
14. Redundancy mistaken for damage (NOETHER dry-run) → probe and map nulls include the isotropic case.
15. Unrequested subagents / laptop-tethered chains → audits are the only agents; jobs are
    server-side.
16. Obscurity → §0 plain-language rule; the cold-reader audit is a freeze gate.

## 14. References (claim-level checks recorded in the journal before any is cited in a result)
CMAP — Prakash et al. 2024 (arXiv 2402.14811); cross-model affine maps — arXiv 2503.04429;
unlearning-depth patching (UDS) — arXiv 2605.24614; SAE transfer — Kissane et al. 2024 (AF post);
crosscoder sparsity artifacts — arXiv 2504.02922; WMDP / RMU — arXiv 2403.03218; "unlearning
alters retrieval, not knowledge" — arXiv 2410.06606; Gemma Scope 2 (Dec 2025); Molmo2 / MolmoAct2
(arXiv 2605.02881); DeepSeek V4 cards (HF, read 2026-09-02). Each enters a result doc only with
the sentence it supports and the location of the supporting text.
