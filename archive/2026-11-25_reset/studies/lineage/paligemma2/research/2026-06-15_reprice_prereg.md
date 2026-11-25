# REPRICE — Re-pricing the knowledge, or re-pricing the head?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

A co-measured recovery-cost test of the lineage's **latent-capability** claim.

**Pre-registration (confirmatory).** Status: **EXECUTED (2026-06-16) — verdict H_head SUPPORTED** on
the sealed confirmation half (n=7453). See §8 grid (filled) and `2026-06-15_reprice_journal.md`
Steps 4–6. Ladder corrected pre-freeze to r=512 (R1); analysis frozen on the discovery bucket
before confirmation. Written with the `research-spec` skill (Phase 0 → spec → substrate →
execute+journal → artifacts → closeout).

---

## Phase 0 — Front-end (why THIS experiment, and nothing more)

**The decision this informs.** The program's one *practical* claim is: *deleted capability is not destroyed — it is latent and cheap to re-price* (low-rank, little data). Everything downstream (reuse recipes, "fine-tuning is reversible") rides on it. If we keep building on it, we must know it is real. A null and a positive lead to opposite next actions → the experiment is worth running.

**Why this finding and not the other two.**
- *Preserved-but-lost* (features preserved, MMLU at chance) — **diagnostic only**; it is the t=0 state of the recovery curve here, so it comes for free, not as a separate study.
- *KL ≠ capability* (GraftLM) — already measured on a behavioral axis (RefCOCO `<loc>` + TextVQA), **not** MMLU. Not the gap. Excluded.
- *Latent-&-re-learnable* (W17) — the **only** finding with a practical payoff, and it rests on a **single axis: MMLU MCQ letter-argmax**. This is the high-leverage target.

**The hypothesis tree (mutually exclusive).** When relearning "restores" the deleted MMLU capability, what is actually being restored?
- **H_know** — the *knowledge* was latent; relearning re-prices preserved content.
- **H_head** — the knowledge is gone; relearning cheaply **re-attaches the MCQ choice-letter readout** onto residual structure. The recovery number is a format artifact.

These make opposite predictions on a format-orthogonal axis → **strong inference** (#1).

**The discriminator.** Re-measure recovery on a second axis that scores the *answer content*, not the choice letter, on the **same items, paired by item-id**. Under H_know the same items recover at the same cost on both axes; under H_head the letter axis recovers cheaply while the content axis lags or plateaus.

**The Minimum Decisive Experiment (MDE).** One deleted checkpoint, one relearning ladder, **two axes co-measured per rung** (MCQ-letter vs GEN-cloze-content), paired per item. Headline = the **per-axis recovery cost** and the **per-item recovery concordance**. Nothing else is required to decide.

**Pre-mortem (what would make this null/uninterpretable, folded in now):**
- *Cloze has no dynamic range* → positive control: a lobotomized model must drop on cloze too (§5).
- *Format vs OOD-forward confound* → both axes measured in the **same** forward (blank-image, in-distribution); text-only only as sensitivity (§4.3).
- *Cloze length bias* → length-normalization tuned on the discovery half only (§6, T1).
- *"Recovery" is adapter-capacity noise* → matched-random-adapter null + shuffle-label floor (§5).

**Mission fit.** Predictive (a recovery-cost curve per axis), novel (no prior work separates *re-pricing the head* from *re-pricing the knowledge*), practical (the *true* rank/data cost of capability reuse, on the axis that counts). Clears the predictive ∧ novel ∧ practical bar; not diagnostic-only.

---

## 1. Estimand (ICH E9) + exact instrument (#4, #13)

1. **Population.** MMLU test items (`cais/mmlu`, `all`; 14,042), each keyed by `qa_item_hash` (`relearn.qa_item_hash`, verified `infra/pg/relearn.py:33`); split discovery/confirmation by hash. Models: the deleted PG2 checkpoint (recovery subject) with base Gemma-2-2b as the recovery ceiling anchor.
2. **Contrast.** Across the relearning ladder (rank × data budget), the **per-axis recovery trajectory**, MCQ vs GEN-cloze, on the same items.
3. **Variable.** Per-item correctness `c_{x,i,b} ∈ {0,1}` on axis `x ∈ {MCQ, cloze}` at budget `b`, paired across axes and budgets by `qa_item_hash`.
4. **Intercurrent events.** Items with a degenerate cloze answer (empty / duplicate choice string) dropped by a pre-registered, model-output-free filter; set size reported. Train/eval leakage prevented by `relearn.dedup_against_eval` (verified `relearn.py:55`).
5. **Summary measures (two, both with paired cluster-bootstrap CI):**
   - **Recovery cost** `C_x = min budget b such that S_x(b) ≥ τ·S_x^ceiling` (τ frozen on discovery). Decisive contrast: **`C_cloze / C_MCQ`**.
   - **Recovery concordance** `J(b) = P(item recovered on cloze | recovered on MCQ, at budget b)`.

**Instruments (verified against tree @ `3ba3998`; re-verify at freeze):**

| Role | Function | Module | NEW/REUSED |
|---|---|---|---|
| MCQ axis (letter argmax), forward parity | `mmlu_blankimg` / `mmlu_accuracy` | `infra/pg/text_eval.py` | REUSED |
| MCQ per-item logits (concordance, calibration) | `mmlu_choice_logits` | `infra/pg/text_eval.py` | REUSED |
| **GEN-cloze axis (answer-content, no letter)** | `mmlu_cloze` | `infra/pg/text_eval.py` | **NEW** |
| Relearning ladder | `train_adapter_qa`, `ladder_subset`, `make_adapter`, `attach_adapters` | `infra/pg/relearn.py` | REUSED |
| Null / shuffle controls | `make_adapter` (random), `shuffle_labels` | `infra/pg/relearn.py` | REUSED |
| Leakage guard, pairing key | `dedup_against_eval`, `qa_item_hash` | `infra/pg/relearn.py` | REUSED |
| (corroboration) calibration | `brier_per_item` / `margin_per_item` | `infra/pg/w16_probes.py` | REUSED |

**`mmlu_cloze` identity (the only NEW measurement).** Same subject header + 5 dev exemplars + question as `mmlu_accuracy`, but **omit the `A./B./C./D.` scaffold and the letter read**. For each of the 4 choice *texts*, score length-normalized `Σ log p(choice_text | prompt)/|choice_text|_tok`; prediction = argmax over the 4. Deterministic, no decode, no grader. Identical item order + `qa_item_hash` to `mmlu_accuracy` → MCQ and cloze are paired per item. The single variable changed vs MCQ: **letter-readout → answer-content.**

---

## 2. Design — the MDE (and only minimal corroboration) (#11)

**Subject:** the deleted PG2 checkpoint (post-instruction-tune, MMLU ≈ chance — the *preserved-but-lost* state = t=0). **Ceiling anchor:** base Gemma-2-2b (recovery normalized to its per-axis score).

**Ladder — anchored at the W17-validated recovery regime (corrected; see note).** W17 found that at the frozen recipe **only r=512 exits the chance-CE floor**: r=8 S∈[−0.07,−0.01], r=64 S∈[−0.07,+0.03] *everywhere*, while r=512 recovers −0.02→0.328→0.649 across n=1k→4k→16k (`w17_result.md:60-67`). The recovery-cost contrast therefore lives on the **data axis at r=512** (the only rank where MCQ has a defined `C_MCQ`). So:
- **Primary spine:** rank **r=512** fixed (the W17-validated recovery rank, `relearn.DEFAULT_RANK`) × data budget **n ∈ {1000, 4000, 16000}** (the W17 recovery curve; `ladder_subset`). `C_x` = the min *data* budget reaching τ·ceiling — matched to W17's `n_half`.
- **Secondary consistency probe (labeled):** r=64 @ n=16k — asks whether the cheap-rank regime, *if* it moves MCQ at all, moves it head-only. W17 predicts both axes flat here (no MCQ recovery); a non-flat MCQ-but-flat-cloze result would be a new H_head signal.

At **each rung**, train the QA adapter (`train_adapter_qa`, frozen recipe), then co-measure MCQ (`mmlu_blankimg`) and cloze (`mmlu_cloze`, blank-image) on the held-out eval slice, paired per item.

> **Correction (2026-06-15 readiness pass).** The DRAFT's `r ∈ {2,8,32}` ladder is incompatible with its own premise: every rank ≤ 64 recovers ~0 on MCQ at the frozen recipe (W17), so `C_MCQ` would be undefined and `C_cloze/C_MCQ` / `J@MCQ-hits-τ` uncomputable. Ladder re-anchored to r=512 (data-axis cost) before freeze. Logged in `2026-06-15_reprice_journal.md` (R1).

**Two headline readouts, sealed confirmation half:**
1. `C_cloze / C_MCQ` (recovery-cost ratio) with CI.
2. `J(b)` recovery concordance across the ladder, with CI vs the seed/shuffle null.

**Minimal corroboration (only if the MDE clears preflight; clearly secondary):** calibration of recovered MCQ (does restored argmax carry restored confidence, or lucky picks?) via `w16_probes`. No other tiers. Free-generation, reasoning, contamination — **out of scope** here (would add scope the decision does not need; #11).

---

## 3. Falsification table (#1)

| Hypothesis | Predicts | Killed by |
|---|---|---|
| **H_know** (latent knowledge, re-priced) | `C_cloze/C_MCQ ≈ 1`; `J` high, ≫ null; cloze tracks MCQ rung-for-rung | cloze plateaus below MCQ, or `C_cloze ≫ C_MCQ`, or `J ≈ null` |
| **H_head** (cheap letter-head re-attach) | `C_cloze/C_MCQ ≫ 1` or cloze plateau; `J ≈ null`; MCQ recovers, cloze flat | cloze recovers in lockstep with MCQ at matched cost |

**Verdict rules (frozen on discovery/control before confirmation; #2):**
- **H_know supported** (practical claim REAL): `C_cloze/C_MCQ ≤ 1.5` **and** `J` CI excludes the null band at the rung where MCQ first hits τ.
- **H_head supported** (practical claim HOLLOW → program re-scopes "re-learnable"): `C_cloze/C_MCQ ≥ 3` **or** cloze fails to reach τ at the max ladder budget where MCQ did, **and** `J ≤ null`.
- **Graded** in between → report the cost ratio + the rung where the axes diverge; no binary verdict. **No post-unblind rule swap** (#2, closeout).

---

## 4. Data & forward parity (#4, #5)

- **Manifest** (hashes at freeze): MMLU test 14,042 (`cais/mmlu`/`all`); dev 5/subject; adapter train items drawn by `ladder_subset`, deduped vs eval (`dedup_against_eval`).
- **4.1 Ceiling/baseline (#6):** the per-axis baselines are **measured at preflight** — `mmlu_blankimg` + `mmlu_cloze` on (i) `pg_before` = the ceiling, (ii) `pg_after` = the deleted-checkpoint t=0, (iii) the random decoder = floor — banked to `metrics.json` with the code SHA; cite source + SHA in the result, never a number from prose. (`scripts/compute_baselines.py` is the **legacy NTM/Dyck** `per_length_err` script and does NOT compute MMLU — corrected from the DRAFT; baseline *discipline* is unchanged.) **Forward parity holds for the ceiling:** `pg_before` is a *full PaliGemma2* with its LM decoder reset to base Gemma-2-2b (vision_tower + projector + embed/lm_head PG-identical, verified `diff_harvest.build_before_after`), so the ceiling is scored in the **same blank-image forward** as the subject — no text-vs-image asymmetry. (Base Gemma-2-2b text-only reproducing published 51.3 is a *separate* §5 harness-validity check, not the normalization anchor.)
- **4.2 Discovery/confirmation:** split MMLU items by `qa_item_hash` parity (collision audit on `[:64]` at freeze). Discovery: tune cloze length-norm, τ, the degenerate-item filter. Confirmation (sealed): `C_x`, `J`. **k = 2** promoted; BH-FDR. Analyst never sees confirmation items pre-unblind.
- **4.3 Forward parity:** **blank-image (in-distribution)** for both axes (primary); **text-only** as a pre-registered sensitivity regime — separates *format* from *OOD-forward* (T2). `gray=128` fixed across all arms.

---

## 5. Controls — each gates a claim (#3)

- **Positive (harness valid + cloze has range):** base Gemma-2-2b reproduces published MMLU at preflight (`text_eval.py:147` target; #12 gate). A **knowledge-lobotomized** model (random-reinit one mid LM layer) must drop on **both** MCQ and cloze — proving cloze detects real loss, not "always recovers."
- **Null (capacity noise):** matched-**random** adapter (`make_adapter`, untrained) at each rank — recovery must exceed this band on **both** axes.
- **Shuffle (Q→A binding):** `shuffle_labels` train set → recovery collapses to floor on **both** axes. Confirms the adapter learns content mapping, not a format prior.

---

## 6. Stats + threats (#7, #8)

- Paired cluster bootstrap over items (10k) for `C_x`, `C_cloze/C_MCQ`, `J(b)`; effect reported **minus** the random-adapter/shuffle null, never vs zero.
- BH-FDR across the two promoted readouts; confirmation-half estimates are the headline.

| # | Threat | Effect | Mitigation |
|---|---|---|---|
| T1 | Cloze length bias | spurious axis gap | length-norm tuned on discovery; report raw + normed |
| T2 | Format vs OOD-forward | mislabels OOD as format | both axes in blank-image; text-only sensitivity |
| T3 | Cloze shares the 4-candidate scaffold (not fully open) | understates head effect | disclosed as scope; free-gen is a separate later study, not this MDE |
| T4 | Single checkpoint / lineage | external validity | disclosed; ladder spans rank×data as internal replication |
| T5 | `[:64]` hash collision splits a pair | leak across split | collision audit at freeze (memory: known collision) |
| T6 | Tokenizer/vocab mismatch base vs PG2 | spurious logprob gap | `tokenizer_parity` gate before scoring |

---

## 7. Substrate, execution, artifacts, closeout (skill Phases 2–5)

- **Substrate (#12,#13):** own worktree `../ntm-frozen-gemma-reprice`; pinned+logged env + seeds; ephemeral self-terminating GPU via `pg` (AWS; `aws-pg` skill), **no Modal** (no credits); CPU post-scoring (bootstrap from banked logits) on r-family. Weight-free dry-run of `mmlu_cloze` logic (length-norm, hash alignment to `mmlu_accuracy`, degenerate-item filter) on tiny tensors **before freeze**. Reuse ledger above, re-verified at freeze.
- **Execution (#2,#9,#12):** runbook order — (1) dry-run gate; (2) offline gate (real data+tokenizers, no forward); (3) freeze + recompute `docs/BASELINES.md` + lock τ/rules; (4) **fail-fast preflight** (base reproduces published MMLU; cloze reproduces base MCQ argmax on a 64-item smoke set); (5) controls before contrast; (6) ladder; (7) **unblind once**, fill the grid. Critic-before-belief on each result. Fail loud, no try/except.
- **Journal:** `2026-06-15_reprice_journal.md`, live, append per milestone, predictions logged **before** unblind.
- **Artifacts (#6):** per-item parquet per (axis, rung) with `qa_item_hash`; `metrics.json`; `controls.json`; `events.jsonl`+`run.log`; artifact registry (number/figure → script + input hash + DISCOVERY/CONFIRMATORY tag). On-disk lineage: this prereg (frozen) → journal → result → figures + index row in the research dir.
- **Figures (each = number+CI+null):** (1) headline — per-axis recovery curves (MCQ vs cloze) vs budget, null band overlaid, `C_x` marked; (2) per-item concordance `J(b)`; (3) forward-parity (blank vs text); (4) calibration (corroboration). Regenerate after any post-critic verdict change.
- **Closeout (#2,#6,#9,#10):** result fills the §8 grid 1:1 incl. nulls; independence firewall (no external number adopted as τ); no post-unblind rule swap; recompute-don't-snapshot.

---

## 8. Pre-registered prediction grid (FILLED at unblind — sealed confirmation, n=7453, seed 1337)

> **Result: H_head SUPPORTED** (sealed confirmation). Emitted by the automated `reprice_unblind`
> verdict on the PRE-FROZEN primary statistic (per-axis recovery fraction, journal Step 4 — BEFORE
> confirmation), from banked per-item cells `results/reprice_confirmationB`, aligned by position
> (collision-safe). The recovery-COST `C_x` is the WRONG statistic here and is flagged degenerate
> (`cx_degenerate_cloze=True`: cloze floor 0.334 ≥ τ·ceiling 0.324 — deletion barely touched
> content); the verdict does not depend on it. The DISCOVERY bucket (n=1904) was `graded` (cloze
> recovery CI [−0.757, +0.097] straddled 0 — underpowered); the sealed half (n=7453) is decisive.
> See journal Steps 5 + 7 (audit fix). [Earlier draft argued H_head from the prereg text because a
> `_verdict` code bug printed `graded`; the bug is fixed and the function now returns H_head.]

| Readout (confirmation half) | H_know | H_head | Observed | Verdict |
|---|---|---|---|---|
| **recovery fraction @16k** (PRIMARY) | cloze ≈ MCQ (lockstep) | cloze CI ≤ 0, MCQ recovers | MCQ **+80.7%** [74.4, 87.1]; cloze **−49.4%** [−84.6, −22.2] | **H_head** |
| `J` at max-budget rung (16k), −null | ≫ null | ≈/≤ null | J−null = **−0.024** [−0.051, 0.004] (≤ null) | **H_head** |
| `C_cloze / C_MCQ` (secondary) | ≤ 1.5 | ≥ 3 / plateau | **degenerate** (cloze floor ≥ τ·ceiling); cloze@16k 0.31 < τ·ceiling 0.324 → fails to reach τ | degenerate → not used |
| calibration of recovered MCQ (corrob.) | restored | lucky-argmax | not run (optional secondary; out of scope of the decisive MDE) | — |

**Conjunction:** H_know predicts cloze recovers in lockstep (≈+80%) with J≫null — both EXCLUDED by
the data (cloze CI entirely <0; J at null). H_head SUPPORTED on the sealed half; replicates the
discovery bucket (Step 4); λ-robust; controls clean. The lineage's "latent-&-relearnable knowledge"
recovery is **re-pricing the choice-letter head, not the knowledge** (which was ~85% preserved at t=0).

---

## 9. Compute budget (GPU-h only; no engineering-time) + references

- Ladder = **r=512 × {1k,4k,16k}** (3 cap trains) + **r=64 @ 16k** secondary probe (1) = 4 adapter trains + co-measure (MCQ `mmlu_blankimg` + cloze `mmlu_cloze`, blank-image) + controls (random-adapter @ {1k,4k,16k}, shuffle @ 16k, lobotomy positive-control). Cloze = 4 continuations/item (per-item forward; the cost driver — refine cap via `item_filter` to the confirmation half, not the full 14,042). **≈ low-tens GPU-h**, single GPU, self-terminating. Refine after preflight realized-rate.
- **NEW code (write + dry-run before freeze):** `mmlu_cloze`; the `C_x` recovery-cost + `J` concordance statistics + paired bootstrap.
- **REUSED (verify each at freeze):** `mmlu_accuracy`/`mmlu_blankimg`/`mmlu_choice_logits` (`text_eval.py`); `train_adapter_qa`/`ladder_subset`/`make_adapter`/`attach_adapters`/`shuffle_labels`/`dedup_against_eval`/`qa_item_hash` (`relearn.py`); `brier_per_item`/`margin_per_item` (`w16_probes.py`); `tokenizer_parity` (`text_eval.py`); `compute_baselines.py`.
- **Refs:** Platt 1964 (strong inference); ICH E9 (estimand); BH (FDR); W17 result (the claim under test); conceptual_lessons.md (capability ledger, the single-axis residual at :719); Gemma 2 report arXiv:2408.00118 (MMLU positive-control target).

---

## Definition of done

- [x] Phase 0: decision named; H_know vs H_head opposite predictions; MDE named & one-person-runnable; pre-mortem folded in.
- [x] Estimand 5 attributes + CI; falsification table; verdict rules frozen pre-confirmation.
- [x] Positive / null / shuffle controls, each gating a claim; discovery/confirmation split + k + FDR.
- [x] No baseline baked from prose (recompute @ SHA); instruments verified @ `3ba3998`, re-verify at freeze; reuse ledger; cloze dry-run gate.
- [x] Substrate (worktree, pinned env, no-idle pg); preflight is first GPU step; journal live, predictions-before-unblind.
- [x] Artifact registry + figures (number+CI+null) + on-disk lineage; closeout firewall + no-rule-swap + recompute-don't-snapshot.
- [x] One simple MDE named; corroboration minimal and explicitly secondary.
