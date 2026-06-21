# policy-content-readout — does the deployed-policy "deletion" survive a CLOZE (content) readout?

**Pre-registration (confirmatory).** Tests whether the program's headline claim — *free-standing text
reasoning is genuinely deleted by the time it ships as a π0/π0.5 policy* — holds under a content
(cloze) readout, or collapses (as it did on the Gemma-2 single hop, REPRICE) to "the letter readout
died, content survived." Status: **NOT yet frozen** — freeze requires the three pre-freeze gates in §13.

Substrate map verified against the tree at `1099e90` (worktree off main). Every file:line below was
read directly from the artifacts; no number is taken from prose.

## 0. Status + provenance
- Worktree `../ntm-frozen-gemma-cloze`, branch `science/policy-content-readout`, off main `1099e90`.
- Instrument: NEW orchestration job (§13) reusing `text_eval.mmlu_cloze` + the OWN-EMBED shell. Launcher: AWS `pg`.
- **Substrate (Phase 2 — reproducible, no-idle):** isolated worktree (above; never the shared/main tree);
  the AWS `pg` env image id + the `transformers`/`datasets`/`torch` revisions + the job commit SHA banked
  to `metrics.json`; ALL RNG seeded and logged — bootstrap seed 1337, the random-decoder FLOOR seed
  (s1337, the VLAT floor), the matched-random-ΔW seed, the label-shuffle seed. Ephemeral self-terminating
  GPU job (zero idle). **Reproducibility test:** a second party, given the freeze SHA + logged config,
  reruns the eval and reproduces the headline cloze accuracy (eval-only over cached weights → deterministic).
- **Provenance rule (baseline discipline):** every baseline recomputed **in-run** and cited to its result
  JSON + S3 path + freeze SHA — NEVER transcribed from prose. `scripts/compute_baselines.py` is
  NTM/Dyck `per_length_err`-only and does **not** apply (verified `compute_baselines.py:4-5`;
  `BASELINES_VLAT.md:3`). Anchors to recompute against (cite, don't bake): VLAT @ `c9c8773`
  (`s3://pg-lineage-769063704696/results/vlat_retention_disc/out/retention.json`) and OWN-EMBED
  (`results/ownembed_retention_full`) for the **MCQ** axis (BASE gemma-2b 40.97, FLOOR 24.33, θ=0.10,
  π0 own S_text 0.048, π0.5 0.074). The **cloze** axis has **no prior Gemma-1 baseline** — it is
  measured fresh here.
- **Generation firewall (BINDING):** this is Gemma-1 (`google/gemma-2b`, 18L) only. **NEVER** transport
  REPRICE's PG-2 cloze "~85% retained" number, or REEXPRESS's production gap, as a threshold or anchor
  (`ownembed_retention.py:14`; `reexpress_prereg.md:49`). Published MMLU anchor = **42.3**
  (arXiv:2403.08295), **NOT** 51.3 (`text_eval.py:147`, the Gemma-2 trap; `BASELINES_VLAT.md:14`).

## 1. Question + hypotheses
**The premise, verified:** every readout ever run on the π0/π0.5 *policies* (VLAT, OWN-EMBED) is the
restricted A/B/C/D letter-logit MCQ argmax (`text_eval.mmlu_accuracy`, `:128`; called at
`vlat_retention.py:151`, `ownembed_retention.py:128`). The only true cloze content readout
(`mmlu_cloze`) and the only free-generation readout were run on the **firewalled Gemma-2** lineage,
never on the policies (`reexpress_prereg.md:265`: "π0/π0.5 free-gen content recall is NEW"). REPRICE
established on Gemma-2 that this exact letter-MCQ axis **collapses to chance while full-answer cloze
RETAINS ~85%** (`RESEARCH_INDEX.md:49,58`). So the program's "genuine deletion" on the deployed policy
rests on the one readout REPRICE elsewhere showed can read "deleted" while content is intact — and the
cloze counterpart on the policy is **unrun**.

*Decision the result informs:* does §10's "knowledge essentially gone by the time it ships as a policy"
stand, or collapse to "the letter readout died, content survived into the policy"? This is the loudest
claim in the program and is currently asserted on the axis that, where checked (Gemma-2), gave the
opposite.

| ID | hypothesis | killed by |
|---|---|---|
| **H_head-on-policy** (REPRICE-default by the carry-the-verdict rule) | π0/π0.5 MCQ-letter floors but **cloze content is retained** (cloze accuracy near the Gemma-1 cloze ceiling, well above the cloze floor), under the policy's OWN embedding | cloze accuracy ≈ cloze floor (no content retained) |
| **H_genuine-deletion** (currently asserted) | cloze **also** floors → content genuinely gone at the policy, UNLIKE the Gemma-2 single hop where cloze survived → a real single-hop-vs-deployed dissociation | cloze accuracy ≫ floor (content retained) |
| **H_readout-hardness** (the confound/trap) | "cloze spared, letter collapsed" is generic readout-robustness, not knowledge: a **matched-random ΔW** decoder reproduces the same cloze-spared/MCQ-floored pattern | matched-random-ΔW arm floors cloze (then π0/π0.5 cloze-retained is knowledge-specific) |

## 2. Estimand (ICH E9 + instrument)
- **Population:** π0 (`lerobot/pi0_base`) and π0.5 (`lerobot/pi05_base`) policy decoders, read under their
  **OWN tied `lm_head`-as-embed** Gemma-1 257152-vocab shell (`ownembed_retention._build_ownembed_model`,
  `:55-78`), scored on `cais/mmlu` config `all` **test** split (n=14,042; `text_eval.py:78`), 5-shot
  (dev exemplars), text-only forward (the OWN-EMBED convention, base gemma-2b tokenizer, `ownembed_retention.py:105`).
- **Contrast (treatment):** **cloze content accuracy** vs **MCQ-letter accuracy**, paired per item, for
  each policy against {base `gemma-2b` ceiling, random-decoder FLOOR, **matched-random-ΔW**} (PG1 is an
  OPTIONAL secondary lineage ceiling — base is the primary CEILING; see §5).
- **Variable:** cloze = length-normalized (λ=1) logprob ranking of the 4 answer TEXTS, choices hidden
  (`mmlu_cloze`, `text_eval.py:517`; banks per-candidate (Σlogprob, n_tok) so any λ is a recompute);
  MCQ = letter-logit argmax (`mmlu_accuracy`, `:65`). Per axis: raw accuracy (primary) and
  S_x = (c−FLOOR_x)/(CEILING_x−FLOOR_x) (secondary; CEILING/FLOOR are **axis-specific**).
- **Intercurrent events:** vocab/tokenizer-parity gate fail (a candidate routes through extended-vocab
  rows ≥256000) → abort. Cloze dynamic-range gate fail (CEILING_cloze−FLOOR_cloze too small, §13) →
  the cloze S_x is uninterpretable; fall back to raw cloze accuracy + the paired per-item cloze-vs-MCQ
  concordance, and flag low power (do not relabel).
- **Summary measure:** per policy, raw cloze accuracy with paired **item-bootstrap** CI; the within-axis
  contrasts cloze@policy − cloze@FLOOR and cloze@CEILING − cloze@policy (own-embed); the **paired
  per-item** cloze-vs-MCQ pattern; and own-embed-vs-base-embed equivalence on the cloze axis.
- **Instrument identity:** `mmlu_cloze` run through `_build_ownembed_model`; per-item pairing key =
  **position** in canonical (sorted-subject, row) order — **NOT** `qa_item_hash` (sha1(question[:64])[:12]
  has up to 895-way collisions; `reprice_unblind.py:28-50`). Hash sequence is a reorder tripwire only.

**Scope (load-bearing limit):** the readout is **recognition** (4-candidate content ranking), like MCQ
— it answers *retained-vs-erased*, **NOT** *usable/producible*. Per REEXPRESS (Gemma-2, firewalled),
production ≪ recognition even on the base; "cloze retained" would mean *content recognition survives*,
never "the policy can use the knowledge." State this up front; do not over-read a retained result.

## 3. Design — the Minimum Decisive Experiment
**The MDE is cloze accuracy on π0 and π0.5 under their own embedding, against the in-run cloze
ceiling and floor, paired per-item with the MCQ-letter axis.** If cloze sits near the ceiling while
MCQ sits at the floor → H_head (content retained, letter readout died) → the §10 headline collapses to
the cleaner re-pricing story. If cloze also sits at the floor → H_genuine (real single-hop-vs-deployed
dissociation). The matched-random-ΔW arm is the corroboration that a positive (cloze-retained) result
is knowledge-specific, not generic readout-robustness. No relearning, no training — one eval job over
cached weights.

## 4. Data
- `cais/mmlu` `all` test (n=14,042), dev split for the 5 few-shot exemplars; `Salesforce/wikitext`
  wikitext-2-raw-v1 for the corroborating ppl (as in VLAT). Record the `datasets` revision; re-derive
  the discovery/confirmation split sizes at freeze from `is_discovery`/`is_confirmation`
  (`w16_probes.py:210-215`) over the loaded revision — do not transcribe n=7453/1904.
- Models (repo_ids pinned per-job at G0 via `HfApi().model_info`, no baked SHAs; `entities.py:31`):
  base `google/gemma-2b`, `google/paligemma-3b-pt-224` (PG1), `lerobot/pi0_base`, `lerobot/pi05_base`.
- **Manifest (content-hashed):** bank the `cais/mmlu`/`wikitext` `datasets` revision, item count, and a
  content sha1 of the loaded test split + the 5 dev exemplars; per item bank a sha1 of the 4-candidate
  text set (alongside `qa_item_hash`) so the cloze candidate set is reproducible. **Contamination/leak:**
  the 5-shot exemplars are dev-split, disjoint from the scored test items; assert and log the
  test∩exemplar disjointness (`relearn.dedup_against_eval:55`). Forward-condition parity: identical
  text-only 5-shot forward across cloze and MCQ axes and across all models.

## 5. Controls (each gates a specific claim)
- **Cloze CEILING** (base `gemma-2b`; **PG1 OPTIONAL** — a secondary lineage ceiling, deferred in v1
  because its own-embed extraction is transformers-version-fragile and does NOT change the verdict; base
  is the primary CEILING) and **FLOOR** (random-decoder, `vlat_retention._random_decoder_sd:45` — the
  exact 24.33-anchor construction the OWN-EMBED MCQ run used; the ledger's `swap_back.random_decoder_state_dict`
  cite is superseded by this for anchor-consistency): define the axis-specific dynamic range; recomputed
  in-run. The FLOOR also serves as the **cloze
  positive control** — a random decoder must drop BOTH MCQ and cloze (else cloze "always recovers" and
  detects nothing); `reinit_lm_layer_` (`w16_probes.py`) is the sharper lobotomy positive control.
- **Matched-random-ΔW** (base decoder + a shape-and-Frobenius-matched Gaussian ΔW, `gain_routing.matched_random_delta:156`,
  matched to the π0 decoder ΔW norm): the **readout-hardness null** — does a generic large decoder
  change reproduce "cloze spared, MCQ floored"? If yes, the dissociation is not knowledge-specific.
- **Shuffle (label permutation) — the structure-collapse control:** within each item, randomly permute
  the 4 candidate answer TEXTS and reassign gold to the moved position, recompute cloze (seed logged).
  Cloze accuracy must collapse to chance (≈1/4) — proving the readout tracks answer-CONTENT structure,
  not a length/frequency/position artifact of the candidate set. On the BASE/ceiling this is the cloze
  instrument's validity gate; if cloze does **not** collapse under shuffle, the cloze axis is VOID.
- **Own-embed vs base-embed** on the cloze axis (VLAT base-embed shell vs OWN-EMBED own-embed shell):
  a within-readout, non-power-limited equivalence (own ≈ base ≈ floor ⇒ genuine; own > base ⇒ content
  surfaces only under the co-adapted interface), exactly as the MCQ own-embed run handled it.
- **Paired per-item cloze-vs-MCQ concordance** (position-aligned): the same items' MCQ and cloze outcomes.

## 6. Metrics + frozen decision rules
Frozen on the in-run baselines (control data) **before** the policy contrast:
- **Primary** = raw cloze accuracy of π0/π0.5 (own-embed) with paired item-bootstrap CI, located on the
  in-run cloze [FLOOR, CEILING] ladder.
- **H_head-on-policy** iff, for a policy: MCQ S_text ≤ θ_MCQ (floored, replicating OWN-EMBED) **AND**
  cloze accuracy is **closer to CEILING than to FLOOR** with the item-bootstrap CI excluding the FLOOR
  (content retained), **AND** the matched-random-ΔW arm does **not** reproduce a cloze-retained pattern.
- **H_genuine-deletion** iff cloze accuracy is at the FLOOR (CI excludes CEILING-side retention),
  matching the MCQ floor.
- **H_readout-hardness** iff matched-random-ΔW reproduces cloze-retained/MCQ-floored → the dissociation
  is not knowledge-specific (and neither knowledge verdict is supported).
- θ thresholds (MCQ θ=0.10 inherited from VLAT) frozen before unblinding; cloze "closer to CEILING/FLOOR"
  decided on the in-run cloze span, not on REPRICE's PG-2 number (firewall).

## 7. Statistical analysis plan
- **Item bootstrap** over the n items (paired: resample item indices once, apply to all arms/axes),
  recompute accuracies and S_x → CIs on cloze accuracy and on the cloze−FLOOR / CEILING−cloze contrasts.
  n_boot=1000, seed 1337 logged. (`vlat_swapback.boot_s_text` scaffold reusable.)
- **Pairing by POSITION**, hash sequence asserted equal as a reorder tripwire (HALT on mismatch).
- **Discovery/confirmation split** (`w16_probes.is_discovery`): this is a direct confirmatory test of 2
  NAMED policies — **not a top-k screen, so no k-promotion rule applies**; the split tunes free choices
  (λ, item filters, the "closer-to-CEILING/FLOOR" cut) on the discovery half ONLY, and the sealed
  confirmation half is the headline. BH-FDR across the {π0, π0.5} × {cloze, MCQ} family.
- Power: report cloze accuracy on the raw [FLOOR, CEILING] scale (primary); S_x secondary with its CI;
  if CEILING−FLOOR is small, lean on raw-accuracy CIs (n=14,042 gives tight raw CIs even on a 5pp span).

## 8. Threats-to-validity
| threat | effect | mitigation |
|---|---|---|
| **cloze dynamic range tiny** (REPRICE cloze floor 33.4 / ceiling 38.2 ≈ 5pp on Gemma-2) | S_x uninterpretable, can't tell retained from gone | §13 preflight measures the Gemma-1 cloze span FIRST; primary = raw accuracy with n=14k CIs; gate the run on adequate range |
| readout-hardness (recognition>production generic gap, REEXPRESS 52%→17%) | cloze-spared is generic, not knowledge | the matched-random-ΔW arm (H_readout-hardness killer) |
| firewall breach (importing PG-2 ~85% as a threshold) | false anchor | recompute cloze ceiling/floor in-run; θ on Gemma-1 scale; published anchor 42.3 not 51.3 |
| vocab mismatch (candidate routes through extended-vocab ≥256000 rows) | wrong logprobs under base tokenizer | §13 vocab-parity gate (chimera-style check) before the contrast |
| power limit (BASE−FLOOR ≈16.6pp MCQ; cloze span unknown) | sub-θ absolute label straddled | within-readout own≈base/own≈floor equivalence (non-power-limited) + point estimates, as VLAT/OWN-EMBED did; report, don't relabel |
| recognition ≠ usable | over-reading a retained result | scope §2: cloze answers retained-vs-erased only; production is a separate (firewalled) axis |
| interface mismatch (cloze floors due to decoder↔own-embed framing, not erasure) | false H_genuine | own-vs-base equivalence + base/PG1 ceiling + matched-random floor anchor the readout (as MCQ own-embed did) |

## 9. Blind protocol + runbook (strict order)
0. **At freeze:** start the live research journal `2026-06-19_policy_content_readout_journal.md`, and
   **log the predicted value for every §11 grid cell BEFORE the GPU contrast unblinds** (HARKing guard +
   blind-analysis provenance); append at every milestone, never backfill.
1. **Weight-free dry-run (pre-freeze):** position-alignment == hash-tripwire on a tiny synthetic item
   set; λ-recompute of banked (logprob, ntok) reproduces `cloze_predict`; matched-random-ΔW norm-match;
   the [FLOOR, CEILING] S_x arithmetic on planted accuracies. No GPU.
2. **Fail-fast preflight (first GPU step):** reproduce the OWN-EMBED **MCQ** anchors (base 40.97 ±tol,
   FLOOR 24.33 ±tol, π0 own S_text ≈0.048) to prove the shell is wired; **measure the cloze CEILING
   (base/PG1) and FLOOR (random-decoder) and assert the cloze dynamic-range gate (§13)**; run the
   vocab-parity gate. Abort on any fail.
3. **Controls before contrast:** ceiling, floor, matched-random-ΔW, and the cloze positive control
   (random/lobotomy drops both axes) — freeze nothing after seeing π0/π0.5 cloze.
4. **Unblind once:** fill §11 grid whatever the result. H_genuine / H_head / H_readout-hardness / VOID
   (degenerate range) reported, not relabelled; do NOT reinterpret the prior MCQ "genuine deletion"
   verdict post hoc.
5. Critic-before-belief (an independent adversarial audit of the verdict against the artifact, before it
   is believed); fail-loud (no try/except, no synthetic fallback). **Post-critic regeneration:** if the
   audit changes the verdict, regenerate every downstream figure/table (they otherwise silently keep the
   pre-critic verdict) and keep every reported CI inside the frozen instrument.

## 10. Artifacts + figures
- `policy_content_readout.json` (`metrics.json` role): per-axis per-model accuracy + S_x + item-bootstrap
  CIs; cloze [FLOOR, CEILING] span; matched-random-ΔW + shuffle arms (`controls.json` role); paired
  per-item cloze-vs-MCQ; verdict_basis; verdict. Per-item banked (cloze logprobs[N,4], ntoks[N,4], MCQ
  letter-logits[N,4], correct_idx, position) + `run.log` + append-only `events.jsonl` + realised GPU-h/stage.
- **Artifact registry:** a `registry` block mapping every reported number/figure → its generating script
  + input content-hash + a DISCOVERY/CONFIRMATORY tag. On-disk lineage prereg(frozen)→journal(live)→
  result→F1/F2; the result fills this §11 grid and **updates `studies/lineage/RESEARCH_INDEX.md`**
  (live-vs-historical). Every figure links to its registry row.
- **F1** the policy ladder: cloze vs MCQ accuracy for {base, π0, π0.5, FLOOR, matched-random-ΔW}
  (PG1 added iff the optional arm is run), CEILING/FLOOR bands overlaid — does π0/π0.5 cloze sit at the floor (with MCQ) or near the ceiling?
  **F2** paired per-item: among items the base knows (cloze-correct), what fraction does π0/π0.5 still
  rank correctly (cloze) vs answer by letter (MCQ). Each panel: CI + floor/ceiling overlaid + provenance.

## 11. Pre-registered prediction grid (filled at unblind)
| model (own-embed) | MCQ acc (S_text) | cloze acc | cloze vs [FLOOR,CEILING] | cloze−FLOOR CI | verdict |
|---|---|---|---|---|---|
| base gemma-2b (CEILING) |  |  |  |  | — |
| PG1 (OPTIONAL — deferred v1) |  |  |  |  | — |
| random-decoder (FLOOR) |  |  |  |  | — |
| matched-random-ΔW |  |  |  |  | (readout-hardness) |
| **π0** |  |  |  |  |  |
| **π0.5** |  |  |  |  |  |

## 12. Compute budget + references
- One self-terminating AWS `pg` GPU job (`--no-weights`): build the own-embed shell per policy + base +
  PG1 + floor + matched-random-ΔW; run `mmlu_cloze` (+ paired `mmlu_choice_logits`) over n=14,042, 5-shot,
  text-only. ~a few GPU-h (eval only; cf. OWN-EMBED full split). Smoke on a tiny item subset first.
- **References (each claim-level cite-verified at the cited lines; tagged predicted-by vs consistent-with):**
  - REPRICE (`RESEARCH_INDEX.md:49,58`; `reprice_journal.md:223-245`) — **consistent-with / motivating
    contrast** (NOT predicted-by): cloze≫MCQ recognition-retained on Gemma-2; motivates H_head-on-policy,
    never a transported threshold (firewall).
  - OWN-EMBED (`ownembed_journal.md:316-332`; `RESEARCH_INDEX.md:80`) — the MCQ "genuine deletion" claim
    this experiment puts under test.
  - VLAT (`vlat_swapback.py`; `BASELINES_VLAT.md:27-37` @ `c9c8773`) — **predicted-by**: the S_text
    estimand + BASE 40.97 / FLOOR 24.33 / θ=0.10 MCQ anchors this inherits and recomputes in-run.
  - REEXPRESS (`reexpress_production_gap.json`; `reexpress_prereg.md:13-22`) — **consistent-with** the
    known recognition>production / generative-discriminative (ELK) gap; motivates the shuffle +
    matched-random-ΔW readout-hardness controls. (Its claim-level cite to the ELK literature is OWED upstream.)
  - All Gemma-1 numbers recomputed in-run; no cross-generation transport.

## 13. Reuse ledger + required pre-freeze gates
**REUSED (verified present @ `1099e90`):** `text_eval.{mmlu_cloze:517, _q_block_cloze:472,
_score_cloze_window:496, mmlu_accuracy:65, mmlu_choice_logits:253}`; `ownembed_retention.{_extract_own:36,
_own_head_key, _build_ownembed_model:55}`; `vlat_swapback.{build_swapback_sd:36, assert_no_action_expert:30,
s_text, boot_s_text}`; `pi0_port.remap_backbone_lm:18`; `swap_back.{random_decoder_state_dict:75, s_text,
boot_s_text, theta_forget}`; `gain_routing.{matched_random_delta:156, null_band:196}`;
`w16_probes.{is_discovery:210, is_confirmation:214, reinit_lm_layer_}`; `relearn.qa_item_hash:33`;
`reprice_unblind.{aggregate:26 (position-alignment contract), _verdict:95}`; `reprice_stats.{cloze_predict:47,
cloze_correct:59}`; `entities.ENTITIES:31`.
**NEW (this job):** the orchestration `policy_content_readout.py` that runs `mmlu_cloze`+`mmlu_choice_logits`
on the SAME items (paired by position) for the default arms {base, random-floor, π0, π0.5, matched-random-ΔW}
— base/floor/matched-random-ΔW under base-embed, π0/π0.5 under own-embed (PG1 own-embed is the OPTIONAL
secondary ceiling, deferred v1); the cloze [FLOOR,CEILING] dynamic-range bank; the label-shuffle control;
the paired item-bootstrap; the discovery/confirmation split; the verdict logic (§6); the vocab-parity gate. (Residual-decode probe is an OPTIONAL sensitivity — no activation classifier exists; the head is
NOT action-repurposed (`pi0_port.py:27`, `vlat_swapback.py:30-33`), so content is readable through it and
this is not required.)

**Required pre-freeze gates (the spec's value over running blind):**
1. **Cloze dynamic-range gate** — measure CEILING_cloze (base/PG1) and FLOOR_cloze (random-decoder) on
   Gemma-1; if the span is too small for a usable S_x (REPRICE's was ~5pp), freeze the **raw-accuracy**
   primary + n=14k item-bootstrap, and document S_x as low-power. Do NOT proceed assuming a clean S_x.
2. **Vocab/tokenizer-parity gate** — confirm every cloze candidate text tokenizes into shared base-vocab
   rows (<256000) so the base gemma-2b tokenizer resolves them under the 257152 own-embed shell
   (chimera-style check; the RE-EXPRESS extended-vocab check, `ownembed_journal.md:47-48`).
3. **Weight-free dry-run (§9.1)** green: position-alignment vs hash-tripwire, λ-recompute of banked
   (logprob, ntok), norm-matched ΔW, S_x arithmetic, AND the label-shuffle (permuted candidates → cloze
   accuracy == chance on planted logprobs).
