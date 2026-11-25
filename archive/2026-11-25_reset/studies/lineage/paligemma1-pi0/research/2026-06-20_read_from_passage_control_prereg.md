# read-from-passage control — is the deployed-policy "deletion" a gone *fact* or a dead *reader*?

**Pre-registration (confirmatory).** Tests whether the program's headline claim — *free-standing
factual knowledge is genuinely deleted by the time the model ships as a π0/π0.5 policy* (PCR,
`H_genuine-deletion`) — is a claim about **erased knowledge** or, instead, a claim about a **dead text
reader**. Every readout that floors on the policy (VLAT MCQ, OWN-EMBED MCQ, PCR cloze) requires the
backbone to *read text at all*; a policy that has lost text processing floors a recall readout whether
or not the fact is still stored. "The fact is gone" and "the reader is gone" are **observationally
identical on every readout run to date**. This job separates them with one cheap eval. Status: **FROZEN
at tag `rfp-freeze-2026-06-20`** — the four §13 pre-freeze gates all passed on real weights at the smoke
(journal 2026-06-20): §13.3 weight-free dry-run green; §13.1 dynamic range (base CEILING RFP cloze 1.000
vs FLOOR 0.160, span 0.84); §13.2 vocab-parity (max tok 235251 < 256000); §13.4 no-passage leakage (base
without passage 0.227 ≈ FLOOR → needs reading, not priors). Decision rules (§6 `reader_verdict`) were
frozen in code before any contrast.

Substrate map verified against the tree at `87a1a65` (worktree `../ntm-frozen-gemma-rfp` off main).
Every file:line below was read directly from the artifacts; no number is taken from prose.

## 0. Status + provenance
- Worktree `../ntm-frozen-gemma-rfp`, branch `science/read-from-passage-control`, off main `87a1a65`.
- Instrument: a NEW read-from-passage dataset adapter + a NEW readout pair (`passage_cloze` /
  `passage_choice_logits`) that reuse PCR's **pure scoring core and entire orchestration verbatim**
  (§13). Launcher: AWS `pg` (aws-pg skill; `--no-weights`, S3-cached Gemma-1 / π0 / π0.5).
- **Substrate (Phase 2 — reproducible, no-idle):** isolated worktree (above; never the shared/main
  tree); the AWS `pg` env image id + `transformers` / `datasets` / `torch` revisions + the job commit
  SHA banked to `metrics.json`; ALL RNG seeded and logged — the synthetic-item generator seed, the
  random-decoder FLOOR seed (s1337, the VLAT floor), the matched-random-ΔW seed, the label-shuffle
  seed, the bootstrap seed (1337). Ephemeral self-terminating GPU job (zero idle). **Reproducibility
  test:** a second party, given the freeze SHA + logged config, regenerates the synthetic item set
  (deterministic from the seed + content-hash) and reproduces the headline read-from-passage accuracy
  (eval-only over cached weights → deterministic).
- **Provenance rule (baseline discipline, CLAUDE.md):** every baseline recomputed **in-run** and cited
  to its result JSON + freeze SHA — NEVER transcribed from prose. `scripts/compute_baselines.py` is
  NTM/Dyck `per_length_err`-only and does **not** apply here (verified `compute_baselines.py:4-5` per
  the PCR ledger). The read-from-passage axis has **no prior baseline** — its CEILING (base Gemma-1),
  FLOOR (random-decoder), and readout-hardness null (matched-random-ΔW) are all measured fresh in this
  job, exactly as PCR measured the cloze axis fresh.
- **PCR is the prior under test, cited only via its frozen artifact** (not transported as a threshold):
  `policy_content_readout.json` at `pcr-freeze-2026-06-19` (the PCR result this job protects-or-breaks).
  The PCR MMLU-recall floor side of the dissociation is **recomputed in-run** here (an MMLU-recall arm,
  `mmlu_cloze` verbatim) so both sides of the headline come from one job at one SHA — never quoted from
  the PCR JSON.
- **Generation firewall (BINDING, inherited from PCR §0):** this is Gemma-1 (`google/gemma-2b`, 18L)
  only. **NEVER** transport any cross-generation number (REPRICE PG-2 cloze, REEXPRESS production gap)
  as a threshold or anchor. All Gemma-1 numbers recomputed in-run.

## 1. Question + hypotheses
**The premise, verified.** PCR's headline `H_genuine-deletion` rests on π0/π0.5 flooring BOTH the
MCQ-letter axis (`mmlu_choice_logits`) and the content-cloze axis (`mmlu_cloze`) on `cais/mmlu`
(`policy_content_readout.py:326-333`, verdict `:139-164`). PCR's own `matched_dw` arm established that a
**generic** decoder change of π0's Frobenius magnitude — random direction, no knowledge content —
**also floors both axes** (`matched_dw_decoder:76`; the readout-hardness null). PCR used that to argue a
*retained* result would be knowledge-specific. But the symmetric reading is unclosed: **a policy that
floors everything is exactly what generic damage looks like, and PCR cannot yet tell its specific
"erasure" apart from a backbone that can no longer read text.** Every PCR readout conditions on the
backbone resolving a question against its own prompt; none tests whether that capacity survives.

*Decision the result informs:* does PCR's "knowledge essentially gone by the time it ships as a policy"
stand as a claim about **knowledge**, or collapse to the much weaker, less surprising "**no text
processing of any kind survives at the deployed policy**" — under which the MMLU floor is a dead-reader
artifact and "the knowledge was erased on the way to the robot" is a misread?

The discriminator: a 4-way task whose answer is **present in the prompt** and requires **no stored fact**
(fictional entities ⇒ no parametric retrieval path), scored through the **identical** readout, on π0/π0.5.

| ID | hypothesis | killed by |
|---|---|---|
| **H_reader-intact** (PCR headline LOCKS) | π0/π0.5 score **above FLOOR** on read-from-passage (CI excludes the FLOOR **and** the matched-random-ΔW null), while MMLU-recall floors → the reader works; the MMLU floor is **knowledge-specific deletion**. The cleanest form of the program's thesis: knowing a fact and reading text out are separable, and one dies with the other intact, at the deep end of a real deployment. | read-from-passage **also at FLOOR** |
| **H_reader-dead** (PCR headline RETRACTS) | π0/π0.5 read-from-passage is **at the FLOOR** (CI overlaps the matched-random-ΔW null) → the backbone cannot process text; PCR measured a dead reader, not erased knowledge. Headline shrinks to "no text ability survives at the deployed policy." | read-from-passage **above FLOOR** (CI excludes FLOOR and the null) |
| **H_partial-reader** (headline QUALIFIES) | read-from-passage above FLOOR but **well below the base CEILING** → reading is degraded, not dead; "knowledge gone" holds but co-occurs with substantial reading loss (interpret graded, do not over-claim clean erasure). | read-from-passage at FLOOR **or** at CEILING |

## 2. Estimand (ICH E9 + instrument)
- **Population:** π0 (`lerobot/pi0_base`) and π0.5 (`lerobot/pi05_base`) policy decoders, read under their
  **OWN tied `lm_head`-as-embed** Gemma-1 257152-vocab shell (`policy_content_readout._build_ownembed_model:196`,
  verbatim from `ownembed_retention`), scored on the **read-from-passage item set** (§4): a synthetic
  fictional-entity 4-way in-context-recall set (PRIMARY, N≈2000) and, optionally, RACE-middle
  (naturalistic secondary), 5-shot, text-only forward (base gemma-2b tokenizer; `attn_implementation="eager"`,
  `:207`).
- **Contrast (treatment):** read-from-passage accuracy of each policy against {base `gemma-2b` CEILING,
  random-decoder FLOOR, **matched-random-ΔW** readout-hardness null}, paired per item; and the
  **task-level dissociation** read-from-passage(π0) − MMLU-recall(π0), both recomputed in-run.
- **Variable:** read-from-passage **cloze** = length-normalized (λ=1) Σlogp ranking of the 4 answer
  TEXTS, choices hidden (the `mmlu_cloze` scoring core applied to read-from-passage prompts; banks
  per-candidate (Σlogprob, n_tok) so any λ is a recompute); read-from-passage **MCQ-letter** = letter-logit
  argmax (the `mmlu_choice_logits` read). Per axis: raw accuracy (primary) and
  S_x = (acc − FLOOR_x)/(CEILING_x − FLOOR_x) (secondary; CEILING/FLOOR are axis-specific).
- **Intercurrent events:** (a) **Dynamic-range gate fail** — base CEILING not clearly above FLOOR on the
  discovery half (read-from-passage too hard for base Gemma-1 ⇒ no power to detect a live reader) →
  abort and re-tune item difficulty on discovery only. (b) **Leakage gate fail** — base answers the
  *no-passage* ablation (§5) above FLOOR (item answerable from priors, not reading) → drop those items
  before freeze. (c) **Vocab-parity fail** — a candidate routes through extended-vocab rows ≥256000 →
  abort (reuse `vocab_parity_gate:221`).
- **Summary measure:** per policy, raw read-from-passage accuracy with paired **item-bootstrap** CI; the
  within-axis contrasts acc − FLOOR and CEILING − acc; the policy − matched-random-ΔW contrast (the
  generic-damage discriminator); and own-embed-vs-base-embed equivalence on the read-from-passage axis.
- **Instrument identity:** `passage_cloze` / `passage_choice_logits` (NEW, §13) built on the verified
  pure core `text_eval.{_score_cloze_window:496, _common_prefix_len:482, _common_suffix_len:489}` and the
  left-pad + content-relative `position_ids` + `logits_to_keep=K` forward (`mmlu_cloze:613-624`), run
  through `_build_ownembed_model`. Forward: text-only, eager attention. Returns per-item
  (cloze_logprobs[N,4], cloze_ntoks[N,4], correct_idx, per_item, per_item_hash). Per-item pairing key =
  **position** in the deterministic generated order; `per_item_hash` = sha1((passage+question)[:64])
  sequence asserted equal across all arms (reorder tripwire), exactly as PCR pairs (`:329, :337-340`).

**Scope (load-bearing limit, inherited from PCR §2):** the readout is **recognition** (4-candidate
ranking) — it answers *can the reader resolve a present answer*, NOT *can the policy produce text*. A
read-from-passage pass means **the backbone still reads**, not that the policy is a usable text model.
State this up front; do not over-read an above-floor result into "text generation survives."

## 3. Design — the Minimum Decisive Experiment
**The MDE is read-from-passage cloze accuracy on π0 and π0.5 (own-embed), against the in-run FLOOR
(random-decoder) and the matched-random-ΔW null, on items whose answer is in the prompt and needs no
stored fact.** One eval job over cached weights; no training.
- read-from-passage **above FLOOR** (CI excludes FLOOR **and** the matched-random-ΔW null), while
  MMLU-recall floors → **H_reader-intact**: the reader works, PCR's "deletion" is knowledge-specific, the
  headline locks in its strongest form.
- read-from-passage **at FLOOR** → **H_reader-dead**: PCR measured a dead reader; the headline retracts to
  "no text ability survives."

The matched-random-ΔW null is the load-bearing control: it is exactly "generic damage of π0's magnitude."
H_reader-intact requires π0 to beat it — to be distinguishable from generic damage — on a task that needs
only reading. The base CEILING + no-passage ablation establish the task is doable-by-reading and
needs-the-passage. Everything else (RACE arm, difficulty ladder, cross-chain map) is corroboration.

## 4. Data
- **PRIMARY — synthetic fictional-entity in-context recall (`read_from_passage.build_synth`, NEW §13).**
  Each item: a 1–3 sentence passage stating single-hop relations among **fictional** entities (names,
  places, objects, attributes drawn from fixed ASCII pools, all in shared base-vocab rows <256000), a
  question whose answer is one stated attribute, and 4 same-category choices (1 gold from the passage, 3
  plausible distractors). Fictional entities ⇒ **no parametric retrieval path** ⇒ above-FLOOR can only
  be reading. N≈2000 (ample for tight item-bootstrap CIs at this effect size). Headline difficulty: the
  answer is **stated** in the passage; distractors are same-type fillers. Generator is **seeded and
  content-hashed**; bank the seed, the pools, the per-item (passage, question, 4 choices, gold) sha1,
  and the full-set sha1. 5 fixed **held-out** exemplars with **disjoint** entity pools (assert
  exemplar∩item disjointness, fail-loud).
- **SECONDARY (OPTIONAL, naturalistic) — RACE-middle** (`ehovy/race`, `middle`): off-the-shelf 4-way
  passage-grounded reading comprehension. Bounds the synthetic task's external validity (real prose,
  inference over the passage). Deferred-able in v1 like PCR's PG1 arm; it does not gate the verdict.
  5-shot from the RACE dev/train split, disjoint from scored items; record the `datasets` revision +
  content hashes.
- **Models** (repo_ids pinned per-job via `HfApi().model_info`, no baked SHAs; `entities.py`): base
  `google/gemma-2b`, `lerobot/pi0_base`, `lerobot/pi05_base` (PG1 `google/paligemma-3b-pt-224` OPTIONAL,
  for the cross-chain map only).
- **Contamination / forward parity:** exemplars disjoint from scored items (asserted); identical
  text-only 5-shot forward across the cloze and MCQ axes and across all models and all arms.

## 5. Controls (each gates a specific claim)
- **CEILING** (base `gemma-2b`) and **FLOOR** (random-decoder, `vlat_retention._random_decoder_sd`, the
  24.33-anchor construction): define the read-from-passage dynamic range; recomputed in-run. The FLOOR is
  also the read-from-passage **positive control** — a random decoder must drop the read-from-passage axis
  too (else the axis "always recovers" and detects nothing).
- **No-passage ablation (CONSTRUCT-VALIDITY control, on base + π0).** Re-score the *same items* with the
  passage **removed** (question + choices only). On base, read-from-passage must collapse to **FLOOR** —
  proving the answer requires the passage, not priors (kills the "synthetic items leak world knowledge"
  threat). Items where base answers above FLOOR without the passage are **dropped before freeze**
  (intercurrent-event (b)). This is the control that makes "needs only reading" an estimand attribute,
  not an assumption.
- **Matched-random-ΔW** (base decoder + shape-and-Frobenius-matched Gaussian ΔW to the π0 decoder ΔW,
  `matched_dw_decoder:76` → `gain_routing.matched_random_delta:156`): the **generic-damage null** on the
  read-from-passage axis. H_reader-intact requires π0 read-from-passage to **exceed** this. If π0 cannot
  beat generic damage even on a no-knowledge reading task, "specific erasure" is indistinguishable from
  generic damage and H_reader-dead stands.
- **Shuffle (label permutation), `label_shuffle_acc:62`** — on the CEILING, permuting which slot is gold
  must collapse read-from-passage accuracy to chance (≈1/4), proving the axis tracks answer-CONTENT, not
  a length/position/frequency artifact. If it does not collapse, the read-from-passage axis is VOID.
- **Own-embed vs base-embed** on the read-from-passage axis (the PCR own-vs-base equivalence arm,
  `BASEEMBED_OF`, `:439-460`): own ≈ base ⇒ an at-FLOOR result is genuine, not an own-embed interface
  artifact; own > base ⇒ reading surfaces only under the co-adapted interface (flag, do not over-read).
- **Paired within-job dissociation:** the *same* π0 backbone, *same* readout, on read-from-passage vs
  MMLU-recall (`mmlu_cloze` verbatim). The headline is the gap; it re-establishes (does not re-litigate)
  PCR's MMLU floor at this SHA.

## 6. Metrics + frozen decision rules
Frozen on the in-run control baselines **before** the π0/π0.5 read-from-passage contrast (a NEW
`reader_verdict`, §13 — PCR's `policy_verdict:139` answers a different question and is NOT reused for the
verdict):
- **Primary** = raw read-from-passage cloze accuracy of π0/π0.5 (own-embed), paired item-bootstrap CI,
  located on the in-run [FLOOR, CEILING] ladder, with the matched-random-ΔW null overlaid.
- **H_reader-intact** iff, for a policy: read-from-passage cloze CI **lo > FLOOR** AND CI **lo >
  matched-random-ΔW** accuracy AND accuracy closer to CEILING than to FLOOR — AND (recomputed in-run)
  the policy MMLU-recall cloze is at the FLOOR. → PCR headline LOCKS (knowledge-specific deletion).
- **H_reader-dead** iff read-from-passage cloze CI **hi ≤ FLOOR-side midpoint** (overlaps FLOOR /
  matched-random-ΔW). → PCR headline RETRACTS to "no text ability survives."
- **H_partial-reader** iff read-from-passage cloze CI lo > FLOOR (reads) but CI hi < the CEILING-side
  band (clearly below base). → headline QUALIFIES (knowledge gone + reading degraded).
- **INDETERMINATE** iff the CI straddles FLOOR↔midpoint — report raw accuracy, do not relabel.
- θ_MCQ = 0.10 inherited from VLAT for the paired MCQ-letter axis (frozen before unblinding). All "above
  FLOOR / closer to CEILING" cuts decided on the **in-run** read-from-passage span, never on any
  cross-study number (firewall).

## 7. Statistical analysis plan
- **Item bootstrap** (`paired_item_bootstrap:99`, verbatim): resample item indices once per draw, apply
  to every arm/axis (all position-aligned), recompute accuracies, S_x, and contrasts → CIs on
  read-from-passage accuracy, on acc−FLOOR / CEILING−acc, and on **policy − matched-random-ΔW**.
  n_boot=1000, seed 1337 logged.
- **Pairing by POSITION**; `per_item_hash` sequence asserted equal across all arms (HALT on mismatch).
- **Discovery/confirmation split** (`split_masks:129` → `w16_probes.is_discovery`): this is a direct
  confirmatory test of 2 NAMED policies — **not a top-k screen, no k-promotion rule**. The discovery half
  tunes free choices (item difficulty calibration, the above-FLOOR margin, λ) ONLY; the sealed
  confirmation half is the headline. BH-FDR across the {π0, π0.5} × {read-from-passage, MMLU-recall}
  family.
- **Power:** n≈2000 synthetic items give tight raw-accuracy CIs even on a moderate span; report raw
  accuracy as primary, S_x secondary with its CI; if CEILING−FLOOR is small, lean on raw-accuracy CIs and
  flag S_x low-power (do not relabel) — the PCR convention.
- **Cross-chain map (EXPLORATORY, labeled):** run all arms on read-from-passage across {base, PG1, π0, π0.5}
  to localize where reading collapses (cliff vs slide). No confirmatory weight; corroboration only.

## 8. Threats-to-validity
| threat | effect | mitigation |
|---|---|---|
| synthetic items leak world knowledge (answerable from priors) | above-FLOOR could be parametric recall, not reading → false H_reader-intact | **fictional entities** (no parametric path) + the **no-passage ablation** (§5): base must FLOOR without the passage; drop leaking items before freeze |
| no dynamic range (base floors on read-from-passage) | cannot detect a live reader | dynamic-range gate (§13.1): base CI lo ≫ FLOOR on the discovery half; abort + re-tune difficulty on discovery only |
| task too easy (pure string-copy) — not "comprehension" | external validity: maybe only string-matching survives | distractors are same-category (not just absent strings); difficulty ladder (exploratory) + RACE-middle naturalistic arm; report the construct honestly |
| readout-hardness (PCR's own finding: generic ΔW floors both axes) | an at-FLOOR read-from-passage could be generic damage, not a dead *reader* specifically | this is the point: H_reader-dead is the honest reading when π0 cannot beat the matched-random-ΔW null even on a no-knowledge task; reported as such, not spun |
| long passages break the forward (position_ids / logits_to_keep / [shared\|sep] split) | wrong logprobs | reuse the verified `mmlu_cloze` forward + `_score_cloze_window`; cap passage length; weight-free dry-run on tiny tensors (§13.3); the `_common_prefix/suffix` assert fails loud on a bad split |
| own-embed interface artifact | false FLOOR | own-vs-base-embed read-from-passage equivalence arm (reused) |
| vocab routing ≥256000 | wrong logprobs under base tokenizer | `vocab_parity_gate` (reused); ASCII pools only |
| exemplar leakage | inflated accuracy | held-out exemplars, disjoint entity pools, asserted + content-hashed |
| recognition ≠ production | over-reading an above-FLOOR result as "text model survives" | scope §2: read-from-passage answers reader-alive-vs-dead only |

## 9. Blind protocol + runbook (strict order)
0. **At freeze:** start the live research journal `2026-06-20_read_from_passage_control_journal.md`, and
   **log the predicted value for every §11 grid cell BEFORE the GPU contrast unblinds** (HARKing guard +
   blind-analysis provenance); append at every milestone, never backfill. *(Journal is a freeze-time
   artifact — not created at spec-authoring time.)*
1. **Weight-free dry-run (pre-freeze):** on a tiny synthetic item set — position-alignment ==
   hash-tripwire; λ-recompute of banked (logprob, ntok) reproduces the read-from-passage argmax; the
   [FLOOR, CEILING] S_x arithmetic on planted accuracies; the label-shuffle collapses to chance on
   planted logprobs; the [shared|sep] continuation split holds for the read-from-passage prompt shape.
   No GPU.
2. **Fail-fast preflight (first GPU step):** reproduce the OWN-EMBED **MCQ** anchors (base 40.97 ±tol,
   FLOOR 24.33 ±tol — recomputed, never transcribed) to prove the own-embed shell is wired; **measure the
   read-from-passage CEILING (base) and FLOOR (random-decoder), assert the dynamic-range gate (§13.1) and
   the no-passage leakage gate (§13.4)**; run the vocab-parity gate. Abort on any fail.
3. **Controls before contrast:** CEILING, FLOOR, no-passage ablation, matched-random-ΔW, label-shuffle —
   freeze nothing after seeing π0/π0.5 read-from-passage.
4. **Unblind once:** fill the §11 grid whatever the result. H_reader-intact / H_reader-dead /
   H_partial-reader / INDETERMINATE reported, not relabelled. **Do NOT reinterpret PCR's frozen
   verdict post hoc** — this job either LOCKS or RETRACTS it via the pre-registered rule (§6), with both
   readings reported if the rule turns out ambiguous (no post-unblind rule swap; firewall on PCR's number).
5. Critic-before-belief (independent adversarial audit of the verdict against the artifact, before it is
   believed); fail-loud (no try/except, no synthetic fallback). **Post-critic regeneration:** if the
   audit changes the verdict, regenerate every downstream figure/table and keep every reported CI inside
   the frozen instrument.

## 10. Artifacts + figures
- `read_from_passage_control.json` (`metrics.json` role): per-axis per-model read-from-passage accuracy +
  S_x + item-bootstrap CIs; [FLOOR, CEILING] span; matched-random-ΔW + no-passage + shuffle arms
  (`controls.json` role); the in-run MMLU-recall dissociation; own-vs-base-embed; `verdict_basis`;
  `verdict`. Per-item banked (cloze_logprobs[N,4], ntoks[N,4], MCQ letter-logits[N,4], correct_idx,
  position) + `run.log` + append-only `events.jsonl` + realised GPU-h/stage. The synthetic item set + its
  content hash banked alongside.
- **Artifact registry:** a `registry` block mapping every reported number/figure → generating script +
  input content-hash + DISCOVERY/CONFIRMATORY/EXPLORATORY tag. On-disk lineage
  prereg(frozen)→journal(live)→result→F1/F2; the result fills the §11 grid and **updates
  `studies/lineage/RESEARCH_INDEX.md`** (live-vs-historical). Every figure links to its registry row.
- **F1 — the reader ladder:** read-from-passage cloze (and MCQ) accuracy for {base, π0, π0.5, FLOOR,
  matched-random-ΔW}, CEILING/FLOOR/null bands overlaid — does π0/π0.5 read-from-passage sit at the FLOOR
  (with MMLU) or above it (reader alive)? CI on every bar.
- **F2 — the dissociation (the headline):** π0/π0.5 on read-from-passage vs MMLU-recall, paired with base
  and the FLOOR/null bands — the knowing-vs-reading double dissociation, one panel. CI + floors overlaid +
  provenance footer.
- **F3 (EXPLORATORY) — cross-chain map:** read-from-passage accuracy across {base, PG1, π0, π0.5} — where
  does reading collapse, cliff or slide? Labeled exploratory.

## 11. Pre-registered prediction grid (filled at unblind)
| model (own-embed) | MMLU-recall cloze (in-run) | read-from-passage cloze | rfp vs [FLOOR, CEILING] | rfp − FLOOR CI | rfp − matched-ΔW CI | verdict |
|---|---|---|---|---|---|---|
| base gemma-2b (CEILING) |  |  |  |  |  | — |
| random-decoder (FLOOR) |  |  |  |  |  | — |
| matched-random-ΔW (null) |  |  |  |  |  | (generic-damage) |
| base, NO-PASSAGE (leakage control) |  | (must = FLOOR) |  |  |  | — |
| **π0** |  |  |  |  |  |  |
| **π0.5** |  |  |  |  |  |  |
| PG1 (OPTIONAL, cross-chain) |  |  |  |  |  | (exploratory) |

## 12. Compute budget + references
- One self-terminating AWS `pg` GPU job (`--no-weights`): build the own-embed shell per policy + base +
  FLOOR + matched-random-ΔW + the two base-embed control arms; run `passage_cloze` +
  `passage_choice_logits` over N≈2000, 5-shot, text-only; recompute the MMLU-recall arm (`mmlu_cloze`).
  Eval-only over cached weights — a few GPU-h (cf. PCR full split). Smoke on a tiny item subset first.
- **References (each claim-level cite-verified at the cited lines; tagged predicted-by vs consistent-with):**
  - **PCR** (`policy_content_readout.py:76,139,326`; `policy_content_readout.json` @ `pcr-freeze-2026-06-19`)
    — the result **under test**: the MMLU floor + the matched-random-ΔW readout-hardness null this job
    re-reads as a possible dead-reader confound. NOT a transported threshold.
  - **VLAT / OWN-EMBED** (`vlat_retention._random_decoder_sd:45`; MCQ anchors BASE 40.97 / FLOOR 24.33 /
    θ=0.10) — **predicted-by**: the FLOOR construction + preflight anchors this inherits and recomputes
    in-run.
  - **In-context retrieval / "needle"-style reading as a no-knowledge probe** — **consistent-with /
    motivating** (NOT predicted-by): motivates the fictional-entity construct; any external citation is
    cite-verified at the claim level before it enters the result doc (cite-verify hard gate). No
    cross-generation transport.
  - All Gemma-1 numbers recomputed in-run.

## 13. Reuse ledger + required pre-freeze gates
**REUSED (verified present @ `87a1a65` by direct read of the PCR job + `text_eval`; re-grep at freeze):**
`text_eval.{_score_cloze_window:496, _common_prefix_len:482, _common_suffix_len:489, _q_block_cloze:472,
mmlu_cloze:517 (the verified left-pad + position_ids + logits_to_keep forward, REUSED verbatim for the
MMLU-recall arm and as the scoring core for the read-from-passage axis), mmlu_choice_logits:253, the
letter-id read recipe :89-94}`; `policy_content_readout.{cloze_acc_lambda:49, label_shuffle_acc:62,
matched_dw_decoder:76, paired_item_bootstrap:99, split_masks:129, _own_head_key:170, _extract_own:177,
_build_ownembed_model:196, vocab_parity_gate:221, ARM_ORDER/BASEEMBED_OF own-vs-base-embed plumbing
:39-42,310-316,439-460}`; `gain_routing.matched_random_delta:156`; `vlat_retention.{_bare_decoder,
_random_decoder_sd:45}`; `vlat_swapback.{build_swapback_sd, load_swapback_model, prefix_decoder_sd,
assert_no_action_expert}`; `pi0_port.remap_backbone_lm:18`; `w16_probes.{is_discovery:210,
is_confirmation:214}`; `entities.ENTITIES`.

**NEW (this job):**
1. `read_from_passage.build_synth(seed, n)` — the seeded, content-hashed synthetic fictional-entity
   4-way in-context-recall generator (passage, question, 4 choices, gold; disjoint held-out exemplars;
   ASCII pools <256000); optional `load_race_middle()` adapter. Returns a uniform item list.
2. `passage_cloze` / `passage_choice_logits` — readout pair mirroring `mmlu_cloze` /
   `mmlu_choice_logits` but consuming the read-from-passage item list and building prompts as
   `[5 exemplars] + passage\nquestion\nAnswer:` (cloze, score 4 answer TEXTS) and `...question\nA. …\nB. …\nAnswer:`
   (MCQ-letter), reusing `_score_cloze_window` / `_common_prefix_len` / `_common_suffix_len` / the
   position_ids + logits_to_keep forward / the letter-id read **verbatim**; emit the IDENTICAL return
   dict shape so all of §7's orchestration is reused unchanged.
3. `read_from_passage_control.py` — orchestration cloned from `policy_content_readout.py` with the two
   axes pointed at (2) over the read-from-passage set + an MMLU-recall co-arm (`mmlu_cloze`); adds the
   **no-passage ablation** arm and the read-from-passage dynamic-range / leakage gates.
4. `reader_verdict(...)` — the frozen §6 decision rule (H_reader-intact / H_reader-dead /
   H_partial-reader / INDETERMINATE). PCR's `policy_verdict` answers a different question and is **not**
   reused for the verdict.

**Required pre-freeze gates (the spec's value over running blind):**
1. **Dynamic-range gate** — measure CEILING (base) and FLOOR (random-decoder) on read-from-passage; if
   base is not clearly above FLOOR (no power to detect a live reader), re-tune item difficulty on the
   discovery half ONLY and do not proceed.
2. **Vocab/tokenizer-parity gate** — every read-from-passage candidate text tokenizes into shared
   base-vocab rows (<256000) under the base gemma-2b tokenizer (`vocab_parity_gate`).
3. **Weight-free dry-run (§9.1) green** — position-alignment vs hash-tripwire, λ-recompute, S_x
   arithmetic, label-shuffle→chance, and the [shared|sep] continuation split on the read-from-passage
   prompt shape, all on tiny planted tensors. No GPU.
4. **No-passage leakage gate** — on base, the read-from-passage set with passages removed must collapse
   to FLOOR; items answerable from priors are dropped before freeze (makes "needs only reading" an
   estimand attribute, not an assumption).
