# FAIRSCRATCH — does the pretrained substrate beat a *fairly-trained* from-scratch decoder? (confirmatory prereg)

> **The access-vs-construction decomposition of "fine-tuning beats from-scratch," done with the
> from-scratch control the program has not yet run fairly. Closes the W17 result-critic's M2
> confound.**

## §0 — Status & provenance

- **Type:** confirmatory prereg (frozen contract). One amendment class permitted: a labelled,
  dated *post-freeze exploratory* note — never a silent edit to a frozen rule (research-spec
  Phase 5; `memory/feedback_no_post_unblind_rule_swap.md`).
- **Freeze:** to be tagged `fairscratch-prereg` at the commit that lands this file, **after**
  (a) the §13 reuse ledger is re-verified line-by-line against the tree at that SHA, and
  (b) the §9.0 weight-free dry-run gate passes. Until both pass, this document is a draft, not a
  freeze.
- **Study:** PaliGemma-2 lineage (`studies/lineage/paligemma2/`). Model generation: **Gemma-2,
  26L** (`google/gemma-2-2b` → `paligemma2-3b-pt-224`). **Generation firewall** (lineage
  `README.md`): never numerically compared to the Gemma-1/π0 work (`gemma-2b`, 18L); the code
  asserts `n_layers==26`.
- **Parent docs (verdicts/labels only; recompute every number from the cited artifact):**
  - W17 recovery surface — `2026-06-10_w17_result.md`, freeze `w17-recovery-surface-prereg` @
    `0e71d06`; artifacts `results/w17/{controls,metrics}.json` + S3 `w17_cellsB_{0..3}`. This
    prereg *closes its M2 confound* and *reuses its frozen controls + pg-arm cells*.
  - W16 dispositional audit — `2026-06-09_w16_result.md` (deletion is real, not a metric
    artifact; the rank-AUC dispersion-robust diagnostic).
  - W15 / GATE3 — `2026-06-05_w15_result.md`, `2026-06-18_gate3_outofspan_journal.md`,
    `2026-06-19_conserved_core_result.md` §D (the **separability** question is *already*
    resolved NEGATIVELY: forgetting/install carriers entangled, no cheap-backbone-reuse win).
    This prereg therefore does **not** re-open separability; it measures the **magnitude**
    question those results do not address.
- **Mission bar (`memory/project_success_criteria.md`):** a *claimed* win requires
  **predictive ∧ novel ∧ practical**. This spec is engineered for **asymmetric value both ways**
  (§1.4): either branch is reportable, neither is pre-favoured.
- **Provenance rule (CLAUDE.md baseline discipline; research-spec #6).** Every number resolves to
  an artifact (run-id + file path + SHA). The "baselines" this study compares against are **not**
  from `scripts/compute_baselines.py` (that governs the NTM/Dyck program and does not cover this
  lineage) — they are the **W17 frozen controls** (`results/w17/controls.json`: the `BEFORE` and
  `FLOOR` per-item arrays) and the **W17 banked pg-arm cells**, both read at the W17 freeze SHA
  `0e71d06`. **Never quote the pg-arm `S_recover` (W17 prose says ≈0.646) — recompute it from
  `results/w17` at analysis time** (and the §9 preflight re-derives it within-run, §6.0).

---

## §1 — Question, hypotheses, falsification table

### 1.1 The decision this informs

W17's central program claim is: *fine-tuning deletion = manifest-capability removal with
**latent**-capability preservation* — the deleted text-QA capability "relearns at ~0.64 of the
BEFORE−FLOOR scale … while an identically-budgeted random decoder learns ~0.00." The load-bearing
contrast is **pretrained-but-deleted decoder ≫ random decoder** at matched budget. But the random
decoder in W17 was trained under a recipe selected on the *pretrained* decoder under a
no-degradation criterion that **never let the random arm enter the label-fitting regime** (its
train-CE stayed at the ln 4 ≈ 1.386 chance floor; W17 §"Recipe-conditionality scope", critic M2).

**Decision:** is the W17 advantage a **genuine property of the pretrained substrate as an
initialization** (the "latent capability" story), or an **artifact of an under-trained
from-scratch baseline** (the textbook hazard the field skips)? And, conditional on a real
advantage, is what the pretrained substrate buys **optimization/sample-efficiency (access)** or
**reachability/generalization the random decoder cannot match even when allowed to fit the labels
(construction)**? The answer re-scopes (or confirms) the program's most-cited result and dictates
whether warm-starting from a related pretrained checkpoint is a *reachability* lever or merely a
*compute* lever.

A null and a positive lead to **different next actions** (§1.4) — so the experiment is worth
running (research-spec Phase 0.1).

### 1.2 Hypothesis tree (mutually exclusive on the primary readout)

Anchor quantities (all on the **sealed confirmation half**, §4.1; metric `S_recover` = fraction of
the `BEFORE − FLOOR` accuracy scale recovered, §2):

- `S_pg` — pretrained-but-deleted decoder, adapted at the decision budget (n=16k, r=512),
  **re-run within this study's environment** and gated to reproduce the W17 banked value (§6.0).
- `S_scr*` — **random/scratch decoder** adapted at the *same* budget under a **fair recipe**
  frozen blind on control data (§6.1) — the recipe W17 never gave it.
- `S_scr=CE` — random/scratch decoder trained to the **same train-CE** `S_pg` reached (more steps
  allowed; the matched-loss arm, §3.2-B).

| hypothesis | one-line claim | primary-readout prediction |
|---|---|---|
| **H_construction** | the pretrained substrate is a genuinely better init: the random decoder cannot reach the readout at matched budget **and** under-generalizes even at matched train-CE | `S_pg − S_scr*` stays large & BH-sig > 0 **and** `S_pg − S_scr=CE` stays > 0 |
| **H_access** | the advantage is optimization/sample-efficiency only: a fair recipe and/or matched train-CE lets the random decoder reach the same readout | `S_pg − S_scr*` shrinks below the instability band δ_eq **or** `S_scr=CE ≈ S_pg` |
| **H_recipe-artifact** (boring) | W17's +0.64 was the crippled-recipe confound; given its own in-budget recipe the random decoder recovers comparably | `S_scr* ≈ S_pg` at matched budget (gap collapses) |
| **H_no-recovery** (boring) | neither recovers under any admissible recipe | both `S_pg` and `S_scr*` near 0 (contra W17's banked pg arm — would itself fail §6.0 preflight) |

`H_access` and `H_recipe-artifact` differ only in *which matching axis* closes the gap (compute vs
none); both oppose `H_construction` on the same readout, which is what strong inference requires.

### 1.3 Falsification table (research-spec #1 — the observation that kills each)

| hypothesis | killed by |
|---|---|
| H_construction | the matched-budget gap `S_pg − S_scr*` falls **within δ_eq** (frozen instability band, §6.3) at the fair recipe, **or** the matched-train-CE arm reaches `S_scr=CE ≥ S_pg − δ_eq` |
| H_access | the matched-budget gap **survives** the fair recipe (> δ_eq, BH-sig) **and** the matched-train-CE arm stays `S_scr=CE < S_pg − δ_eq` (equal label-fitting, worse readout ⇒ not mere optimization) |
| H_recipe-artifact | the fair recipe **passes** its convergence-acceptance gate (§6.1: train-CE enters the label-fitting regime) yet `S_scr*` stays ≪ `S_pg` |
| H_no-recovery | the §6.0 preflight reproduces `S_pg` > 0 (W17 already banked it; this is a wiring gate, not a live hypothesis) |
| **whole design** (no dynamic range) | the §6.1 recipe search **cannot** make the random arm cross the label-fitting gate under *any* pre-stated recipe → verdict `INDETERMINATE-untrainable` (which itself bounds construction cost — §1.4) |

If no admissible result could falsify the program's favoured "latent capability" reading, the
design is broken. It can: `H_recipe-artifact` and `H_access` both falsify it, and both are live.

### 1.4 Why both branches pay (asymmetric value; no favourite hypothesis)

- **H_construction holds** (the elegant W17 result survives a *harder* test — scrutinize, don't
  celebrate): the pretrained-then-deleted substrate is an irreplaceable init — warm-start buys
  *reachability*, not just compute; the "latent capability" claim is firmed against its strongest
  control. *Practical:* always warm-start from the related checkpoint even for a "deleted"
  capability; the measured savings are real.
- **H_access / H_recipe-artifact holds** (a caught confound is a *win* of the process, CLAUDE.md
  Epistemics #2): W17's headline magnitude was inflated by an under-trained baseline; "deleted but
  latent" overstates what the pretrained init uniquely provides. *Practical:* at this budget the
  task is cheaply learnable from a fair scratch recipe / more steps — warm-start saves compute,
  not reachability; this **kills the implicit reachability justification** the program leaned on.
- **INDETERMINATE-untrainable:** the random decoder is simply not trainable to this readout at any
  pre-stated budget — a *lower bound* on the construction cost (the readout needs structure no
  cheap from-scratch run installs), reported as such.

Each outcome changes the next action; none is spun as the other.

---

## §2 — Estimand (ICH E9 five attributes + the exact instrument)

- **Population.** MMLU items (57 subjects), the **sealed confirmation half** defined by
  `w16_probes.is_confirmation` (sha1-bucketed), deduped against the relearn pool by the shared
  item hash `sha1(question[:64])[:12]` (`relearn.dedup_against_eval`). Headline n is the
  confirmation-half item count fixed by the W17 frozen controls (recompute; W17 used n=7,453 —
  **do not hard-code; read from `results/w17/controls.json`**).
- **Treatment / contrast.** `S_recover` of the **random/scratch decoder** vs the
  **pretrained-but-deleted (pg) decoder**, both adapted with a rank-512 hand-rolled adapter on the
  same MMLU `auxiliary_train` ladder subset, evaluated by the same readout. Three pre-specified
  contrasts (§3): (A) matched-budget at the **fair scratch recipe**; (B) matched **train-CE**;
  (C) the budget-surface crossover across the data ladder.
- **Variable.** Per-item correctness 0/1 from `text_eval.mmlu_choice_logits` (5-shot,
  single-letter-token argmax over `[" A"," B"," C"," D"]`), paired across arms by
  `per_item_hash`. The harness asserts `ev["per_item_hash"] == split_hashes` (HALT on mismatch) —
  pairing is guaranteed, not assumed.
- **Intercurrent events.** (i) Items the BEFORE decoder also fails are folded into the scale
  normalization, not dropped: `S_recover = (acc_arm − acc_FLOOR)/(acc_BEFORE − acc_FLOOR)` via
  `swap_back.s_text`, with `BEFORE`/`FLOOR` the W17 frozen control arrays — so the estimand is
  *fraction of the recoverable scale*, robust to items neither model can ever get.
  (ii) Train/eval contamination handled by `dedup_against_eval` (audit counts banked, never
  hidden). (iii) Recipe-induced instrument perturbation (W17's "the instrument perturbs what it
  measures at aggressive settings") is bounded by the §6.1 acceptance gate, which forbids recipes
  that degrade the BEFORE-side positive control.
- **Summary measure.** Seed-mean `S_recover` per arm (≥3 adapter seeds), with a **paired item
  bootstrap** 95% CI on the confirmation half (`swap_back.boot_s_text`); the primary contrasts are
  seed-mean ΔS with paired-bootstrap CI, BH-FDR over the §6 primary family.

**Instrument identity (research-spec #13).** Measurement function
`infra/pg/text_eval.py::mmlu_choice_logits` (returns `choice_logits`, `correct_idx`, `per_item`,
`per_item_hash`, `acc_pct`); forward condition = **text-only, 5-shot, content-relative
`position_ids`, `logits_to_keep=1`** (identical to the trainer's read, `relearn.train_adapter_qa`,
so train and eval share the single-letter-token convention); per-unit alignment key =
`per_item_hash`. Scale endpoints from `results/w17/controls.json` (`BEFORE.per_item`,
`FLOOR.per_item`), normalized by `swap_back.s_text`.

---

## §3 — Design (instruments, the MDE, what each extra piece adds)

All arms reuse the W17 cell unit (`infra/aws_pg/jobs/w17_cell.py`): one
`{decoder, arm, rank, n, seed, eval-split, recipe}` cell → one machine-readable row. The decoder
side is `--decoder random` (the scratch floor, `diff_harvest.build_random_after` /
`swap_back.random_decoder_state_dict`) or `--decoder pg` (the deleted system).

### 3.1 Minimum Decisive Experiment (the cheapest decisive observation)

**MDE = Contrast A, one decision cell.** At the W17 decision budget **n=16,000, r=512**, on the
**sealed confirmation half**, with ≥3 adapter seeds:

> `ΔS_A = S_pg − S_scr*`, where `S_scr*` uses the **fair scratch recipe** frozen blind on control
> data (§6.1), and `S_pg` is re-run within this environment and gated to reproduce the W17 banked
> value (§6.0).

`ΔS_A` within δ_eq ⇒ the W17 advantage was recipe-driven (H_recipe-artifact / H_access). `ΔS_A`
large, BH-sig, > δ_eq ⇒ the advantage survives the fair baseline (H_construction so far). This one
cell, comparing a fairly-trained scratch decoder against the pretrained one at the same budget, is
the whole question in miniature; one researcher can run it.

### 3.2 Corroboration (clearly secondary; each adds one thing)

- **B — matched train-CE arm (the access/construction discriminator).** Train the random decoder
  to the **same last-epoch train-CE** `S_pg` reaches (allow more steps via the trainer's
  `max_steps`; CE target read from the §6.0 pg cell, frozen before the scratch read). Then compare
  `S_scr=CE` vs `S_pg`. *Adds:* the optimization-vs-generalization split — equal label-fitting,
  equal readout ⇒ the pretrained edge was pure optimization speed (**access**); equal label-
  fitting, worse readout ⇒ the pretrained init carries inductive bias the random decoder cannot
  match (**construction**). This is the user-named "match on loss, compare test" experiment.
- **C — budget surface (does scratch ever catch up?).** Run the random arm at the fair recipe
  across the W17 data ladder `LADDER_N=(0,64,256,1000,4000,16000)` at r=512, on the **discovery
  half** (bucket). *Adds:* whether `ΔS` shrinks toward 0 as budget grows (access that closes with
  scale) or is flat/widening (a persistent construction gap). DISCOVERY-tagged; no headline rides
  on it.

### 3.3 What is deliberately NOT in scope (simplicity #11; avoid re-running answered work)

- **Separability / subspace-targeted reuse** — resolved NEGATIVELY by W15 + GATE3 (entangled
  carriers; cheap in/out/random adapter recovers nothing at full scale). Not re-opened.
- **A from-zero-everything scratch model** (random embeddings + random `lm_head`) and
  **full-scale PG2 pretraining-from-scratch at matched compute** — out of budget on single-GPU
  ephemeral infra; disclosed as a scope limit (§8). The random-decoder control isolates the
  **decoder computation's** access/construction split with the I/O interface held fixed, which is
  the right unit and is *conservative for H_construction* (§8 row 1).
- **The conserved-core transplant arm** (freeze/transplant `U_unt` to speed re-acquisition) — a
  *different* sub-question on a *different* generation (Gemma-1); a complementary future direction
  (§12), firewalled out of this spec.

---

## §4 — Data

### 4.1 Manifest, splits, contamination

| dataset | role | source (verify at freeze) | split | hash/audit |
|---|---|---|---|---|
| MMLU `test` (57 subj) | readout population | `text_eval.MMLU_REPO`, `"all"` | discovery = `is_grid_subset`; confirmation = `is_confirmation` (sha1-bucketed) | item order asserted == `controls.json` hashes (HALT on mismatch) |
| MMLU `auxiliary_train` | relearn pool | same repo | `relearn.ladder_subset` (deterministic, nested) | `dedup_against_eval` vs the readout population — audit `{n_in, n_dropped}` banked |
| W17 frozen controls | `BEFORE`/`FLOOR` scale + hashes | `results/w17/controls.json` @ `0e71d06` | — | `C["CONTROLS_OK"] is True` asserted; `BEFORE/FLOOR` per-item arrays read, not re-derived |
| W17 banked pg cells | cross-check for §6.0 | `results/w17/metrics.json` + S3 `w17_cellsB_*` @ `0e71d06` | confirmation | re-run pg cell must land within δ_eq of banked (§6.0) |

- **Discovery↔confirmation firewall (#5).** The §6.1 recipe search, the §3.2-C budget surface, and
  every threshold are computed on the **discovery/bucket** half (or on the BEFORE/FLOOR control
  arrays). The headline ΔS at the frozen fair recipe is read **once** on the **sealed confirmation
  half**. The analyst tuning the recipe never sees the confirmation read.
- **Forward-condition parity.** Train and eval share the single-letter-token, 5-shot,
  content-relative-position read (§2). The 0-shot-train / 5-shot-eval gap is uniform across arms
  (W17 disclosed it as conservative-for-absolute-S; same here).

---

## §5 — Controls (each gates a specific claim)

| control | construction | gates | frozen expectation |
|---|---|---|---|
| **Positive (BEFORE-side)** | adapters on the intact pre-deletion decoder, fair recipe | "the instrument detects a present capability and the recipe doesn't break it" | BEFORE-side bucket MMLU not degraded below the W17 positive-control band (recipe rejected if it degrades — §6.1) |
| **Positive (pg reproduction)** | re-run pg@16k/r512 in-environment | "the harness reproduces W17 → drift-free contrast" (the §9 preflight) | within δ_eq of the banked W17 pg `S_recover` |
| **Null — random/scratch floor** | random decoder, the arm under test | "scratch recovery exceeds no-prior noise" | this *is* the comparison arm; its own n=0 row ≈ FLOOR (S≈0) |
| **Null — shuffled-label (EDL≈0)** | random + pg, `relearn.shuffle_labels` at n=16k | "recovered gains carry answer content, not format" | shuffled S ≈ 0 for both decoders (W17: ≈0.018) |
| **Shuffle / no-information** | label permutation above | structure collapses under permutation | as above |
| **Seed stability** | ≥3 adapter seeds per decision cell + ≥2 random-decoder draws (1337/1338) | "the contrast exceeds seed noise" | per-cell seed spread inside δ_eq (else test voided, §6.3) |

The decisive comparison is `S_pg` vs `S_scr*` — **both relative to the same FLOOR/BEFORE scale**,
never to zero (research-spec #3).

---

## §6 — Metrics & frozen decision rules

> All thresholds below are set **before** the confirmation read, on control/discovery data only.
> No rule is re-derived after unblinding (§Closeout).

### 6.0 Preflight gate (positive control; research-spec #12) — FIRST runbook step

Re-run pg@16k/r512 (3 adapter seeds) in this study's environment; recompute its `S_recover` from
the within-run per-item arrays vs the W17 frozen `BEFORE`/`FLOOR`. **Gate:** the re-run seed-mean
`S_pg` lands within δ_eq of the value recomputed from `results/w17/metrics.json` @ `0e71d06`.
Fail ⇒ HALT (harness drift; no scratch number is trustworthy until this passes).

### 6.1 Fair scratch recipe — frozen by a blind, pre-stated search (the M2 fix)

On the **discovery/bucket** half and the **train-CE only** (never the readout), run a pre-stated
recipe ladder on the **random decoder** at n=16k, r=512:

- lr ∈ {5e-6, 2e-5, 5e-5, 1e-4}; epochs/steps ∈ {1, 3, 6} (via `epochs` / `max_steps`); α=2r
  (the eq1 operating point, `w17_cell` default) — **a frozen grid, decided here**.
- **Convergence-acceptance gate (admissibility):** a recipe is admissible iff, on the control
  calibration slice, the random arm's last-epoch train-CE drops at least **0.30 below ln 4
  (≈1.386)** *and* reaches within **0.15** of the pg arm's last-epoch train-CE at the same n
  (i.e., it **enters the label-fitting regime** — the exact thing W17's random arm failed).
- **Rejection gate (instrument safety):** any recipe that degrades the **BEFORE-side** positive
  control below the W17 positive-control band is rejected (forbids recipes that win by perturbing
  the instrument).
- **Selection rule:** among admissible-and-safe recipes, pick the **lowest train-CE** (best label
  fit); ties broken by fewest steps. This is the **fair scratch recipe**; freeze it.
- **If no recipe is admissible:** verdict `INDETERMINATE-untrainable` (§1.4) — report it; do not
  relax the gate post-hoc.

The pg arm keeps the **W17 frozen recipe** (it already passed W17's no-degradation criterion); the
contrast is "each decoder under a recipe that is *fair to it*."

### 6.2 Matched-train-CE target (Contrast B)

Read the pg@16k/r512 last-epoch train-CE from the §6.0 cell (frozen before any scratch-B read).
Train the random arm (fair-recipe lr, `max_steps` open) until its last-epoch train-CE first reaches
that target ± 0.05; cap steps at 10× the matched-budget step count (beyond which declare
`B-untrainable`). `S_scr=CE` = its confirmation `S_recover`.

### 6.3 Instability band δ_eq

Reuse the W17 δ_eq construction (`infra/pg/w17_metrics_finalize.py`: p95 of the per-draw pooled
**max** |seed-pair ΔS|) recomputed on this study's control cells; **a contrast whose seed spread
exceeds its δ_eq is VOIDED**, not interpreted (W17 m9 discipline). W17's δ_eq@16k ≈ 0.118 is a
*reference*, not a baked value — recompute.

### 6.4 Verdict map (emitted mechanically by the aggregator, §10)

| condition (confirmation half, BH q=0.05) | verdict |
|---|---|
| `ΔS_A > δ_eq`, BH-sig > 0, **and** `S_pg − S_scr=CE > δ_eq` | **H_construction** — pretrained init is a genuine reachability/generalization advantage |
| `ΔS_A > δ_eq`, BH-sig > 0, **but** `S_scr=CE ≥ S_pg − δ_eq` | **H_access** — the edge is optimization speed; matched train-CE closes it |
| `ΔS_A ≤ δ_eq` (gap collapses) **and** fair recipe passed §6.1 | **H_recipe-artifact** — W17's magnitude was the crippled-recipe confound |
| §6.1 finds no admissible recipe | **INDETERMINATE-untrainable** — bounds construction cost from below |
| §6.0 preflight fails | **HALT** — harness drift |

---

## §7 — Statistical analysis plan

- **Estimator.** Seed-mean `S_recover` per arm; contrasts are seed-mean ΔS with a **paired item
  bootstrap** (resample confirmation items, recompute ΔS; `swap_back.boot_s_text` extended to the
  paired difference) — 2,001 draws, percentile 95% CI.
- **Primary family & multiplicity.** m = 2 confirmatory tests: {`ΔS_A > 0` (matched budget),
  `S_pg − S_scr=CE > 0` (matched train-CE)}, BH-FDR at q=0.05. Contrast C and the shuffled/seed
  controls are **secondary/labelled**, not in the primary family.
- **Effect size vs the null, never zero.** Every ΔS is reported against δ_eq (the achievable
  seed-noise floor), and the random arm's own n=0 row anchors S≈0.
- **Stability.** ≥3 adapter seeds × ≥2 random-decoder draws on the decision cell; per-cell spread
  must sit inside δ_eq (§6.3) or the cell is voided.
- **Reporting form.** `value ± stat(boot) ± syst` where the systematic term carries the §8 rows
  (single-recipe-grid, real-embedding control, 0-shot-train gap).

---

## §8 — Threats-to-validity budget

| # | threat | effect on result | mitigation |
|---|---|---|---|
| 1 | random decoder keeps **real embed/lm_head + norms** (not from-zero) | inflates scratch recovery → **conservative for H_construction** (if it still can't catch up, the decoder advantage is robust) | disclosed as scope; the estimand is explicitly the *decoder-isolated* split, not the absolute scratch floor |
| 2 | single recipe **grid** for the scratch arm (search is finite) | could miss a recipe that would let scratch catch up → conservative for H_access | grid pre-stated and wide (lr×steps, §6.1); a near-miss at the gate is reported, not hidden; `INDETERMINATE-untrainable` is an allowed honest verdict |
| 3 | **matched-budget vs matched-loss** ambiguity | "fine-tuning beats scratch" bundles compute, data, and generalization | **resolved by design** — both matching axes are pre-registered (A and B); the verdict map reads them jointly |
| 4 | recipe perturbs the instrument (W17 dose-response: gentle +4.9, aggressive −8 to −16 pts on BEFORE-side) | a hot scratch recipe could "win" by breaking the readout, not by learning | §6.1 rejection gate forbids any recipe that degrades the BEFORE-side positive control |
| 5 | single random-decoder **draw** dominates (W17 used one for the ladder) | draw-specific result | ≥2 decoder draws (seeds 1337/1338) on the decision cell; context-cell discipline from W17 |
| 6 | cross-run harness **drift** (torch/gpu vs W17) | pg side not comparable to scratch side | §6.0 preflight re-runs pg in-environment and gates to the banked value; both arms share one environment |
| 7 | r=512 only on the headline (W17: r≤64 never exits the chance-CE floor) | a rank confound | headline fixes r=512 (W17's validated capacity point); rank is not a claimed axis here (separability is out of scope, §3.3) |
| 8 | confirmation-half **leakage** via recipe tuning | winner's-curse inflation | strict firewall — recipe/search/surface on discovery only; confirmation read once (§4.1) |

---

## §9 — Blind protocol & execution runbook (strict order; gates block the next step)

0. **Weight-free dry-run gate (research-spec #13; before freeze).** Unit-test, on tiny tensors, no
   model/GPU: (a) `s_text`/paired-bootstrap on synthetic per-item arrays returns the known ΔS;
   (b) the §6.1 admissibility + rejection + selection logic returns the expected recipe on a toy
   CE table (incl. the "no admissible recipe" → INDETERMINATE branch); (c) `ladder_subset`
   nesting + `dedup_against_eval` audit counts on toy rows; (d) the §6.4 verdict map on
   hand-built ΔS/CE inputs hits every row. **Gate: all pass → freeze is permitted.** (Distinct
   from step 1: this proves the *logic*; step 1 proves the *wiring*.)
1. **Fail-fast preflight (§6.0).** Re-run pg@16k/r512 (3 seeds); reproduce W17's `S_pg` within
   δ_eq. **Gate.** HALT on fail.
2. **Controls.** BEFORE-side positive control + n=0 random row + shuffled-label rows at the
   candidate recipes; confirm the instrument detects/floors as expected.
3. **Recipe freeze (§6.1).** Run the blind recipe ladder on the random arm (discovery half,
   train-CE only); apply the admissibility/rejection/selection rules; **freeze the fair scratch
   recipe** (or emit INDETERMINATE-untrainable). Log the chosen recipe + every candidate's CE in
   the journal **before** any confirmation read.
4. **Contrast C (discovery).** Budget surface on the discovery half (secondary).
5. **Unblind once.** Read `S_scr*` (Contrast A) and `S_scr=CE` (Contrast B) on the **sealed
   confirmation half**; the aggregator emits the §6.4 verdict mechanically over the banked rows.
   No number re-decided after the read.

- **Live research journal (#9; `memory/feedback_dispositional_journals.md`).** Append-only
  `2026-06-21_fair_scratch_access_journal.md`, started day one; each entry `date · what changed ·
  why · what's open`. **The pre-unblind prediction (which hypothesis, with reasoning) is logged in
  step 3, before step 5** — the contemporaneous record against HARKing.
- **Critic-before-belief (#9).** A second model/person audits the frozen recipe choice + the
  verdict path from raw artifacts before the result is believed; fail-loud throughout (no
  try/except swallowing, no synthetic fallback, no null spun as signal).

---

## §10 — Artifacts, logs, figures, on-disk lineage

- **Per-cell rows** (`cell_*.json`) from `w17_cell.py` → banked to S3 (`results/fairscratch/…`) +
  a slim, sha-pinned `results/fairscratch/{controls,metrics}.json`.
- **Aggregator** (control-plane, mechanical verdict over banked rows; pattern of
  `jobs/w17_unblind.py`) — emits §6.4 verdict + the filled §11 grid; nothing decided by hand.
- **Artifact registry** mapping every figure/number → generating script + input hashes +
  DISCOVERY/CONFIRMATORY tag.
- **Figure suite** (weight-free from JSON; PNG review + PDF paper; CI bands + the null overlaid;
  provenance footer run-id · SHA · input-hash · tag):
  - **F1 — the access ladder:** `S_recover` vs n for pg vs fair-scratch (r=512), δ_eq band, n=0
    floor overlaid. Headline: does scratch close the gap with budget?
  - **F2 — matched-budget vs matched-loss:** `S_pg`, `S_scr*` (matched budget), `S_scr=CE`
    (matched loss), paired-bootstrap CIs. Headline: is the edge optimization or generalization?
  - **F3 — recipe-fairness audit:** train-CE trajectories (pg frozen recipe vs the fair scratch
    recipe vs W17's crippled random arm) with the ln 4 floor + label-fitting gate drawn — the
    visual proof the M2 confound is closed.
- **On-disk lineage:** this prereg (frozen) → journal (live) → result (fills §11) → figures;
  dated naming; indexed in `studies/lineage/paligemma2/README.md` and
  `studies/lineage/RESEARCH_INDEX.md` (verdict label only; never a number).
- **Cite-verify (#4).** No external citation enters the result without a claim-level check;
  internal W15/GATE3/W17 references cite **labels only** at their freeze SHA.

---

## §11 — Pre-registered prediction grid (filled once, at unblinding, whatever the result)

| readout (confirmation half) | frozen prediction *(log in journal step 3)* | observed | verdict |
|---|---|---|---|
| §6.0 pg@16k/r512 `S_pg` reproduces W17 within δ_eq | ☐ | | |
| §6.1 fair scratch recipe admissible? (crosses label-fitting gate) | ☐ | | |
| **Contrast A:** `ΔS_A = S_pg − S_scr*` (matched budget) | ☐ | | |
| `ΔS_A > δ_eq` & BH-sig > 0? | ☐ | | |
| **Contrast B:** `S_scr=CE` vs `S_pg` (matched train-CE) | ☐ | | |
| `S_pg − S_scr=CE > δ_eq`? | ☐ | | |
| Contrast C: does `ΔS` shrink with n? (discovery, secondary) | ☐ | | |
| shuffled-label S (both decoders) ≈ 0? | ☐ | | |
| **Overall verdict** (§6.4: H_construction / H_access / H_recipe-artifact / INDETERMINATE / HALT) | ☐ | | |

---

## §12 — Compute budget & references

- **Compute (single-GPU ephemeral, `pg` launcher; g6e.8xlarge L40S workhorse, p5.4xlarge
  fallback; weights from S3; self-terminating; zero-idle).** Reuses W17 cells verbatim. Estimate
  (recompute envelope at freeze): preflight pg reproduction (3 seeds) ≈ 2–3 GPU-h; recipe ladder
  (≤12 candidates, train-CE only, discovery) ≈ 3–5 GPU-h; decision cells A+B (random arm × 3
  seeds × 2 draws, confirmation) ≈ 3–4 GPU-h; budget surface C (discovery) ≈ 3 GPU-h; controls +
  smokes ≈ 2 GPU-h. **Total ≈ 13–17 GPU-h.** Affordable; fits the "spend a slice on the
  high-leverage cheap question" mandate (CLAUDE.md Epistemics #4).
- **Infra.** `infra/aws_pg/` (`pg run infra.aws_pg.jobs.w17_cell …`, fail-loud, profile `fuelos`,
  `--region us-east-1` always explicit). Multi-cell waves via the server-side `jobs/pipeline.py`
  manifest + the launchd reconciler (NEVER laptop-tethered poll loops).
- **Complementary future directions (NOT in this spec).** (i) conserved-core transplant arm
  (Gemma-1, freeze/transplant `U_unt` to speed re-acquisition of a position task past a
  matched-random-subspace null — `2026-06-19_conserved_core_result.md` §Scope). (ii) the absolute
  from-zero scratch floor (random embeddings) if a budget for short full-scratch runs ever opens.
- **References (internal; labels only, firewall-disciplined):** W17 `2026-06-10_w17_result.md`
  (the surface this closes); W16 `2026-06-09_w16_result.md` (deletion-is-real); W15
  `2026-06-05_w15_result.md` + GATE3 `2026-06-18_gate3_outofspan_journal.md` (separability
  resolved); conceptual master `2026-05-31_conceptual_lessons.md` (manifest/latent · budget ·
  interface axes).

---

## §13 — Instrument & code provenance (verified-reuse ledger)

> Re-verify **every line** against the tree at the freeze SHA before tagging (research-spec #13;
> a false REUSED ships a gap). Signatures below were grepped against the working tree on
> 2026-06-21; line numbers may drift — re-grep at freeze.

### REUSED (verified present)

| component | location (verify at freeze) | role here |
|---|---|---|
| `random_decoder_state_dict(base_lm_sd, seed)` | `infra/pg/swap_back.py:75` | the scratch/floor decoder (scale-matched Gaussian; real embed/lm_head/norms kept) |
| `s_text(a,b,f)` · `boot_s_text(a,b,f)` | `infra/pg/swap_back.py` (imported `w17_cell.py:136`) | `S_recover` + item bootstrap |
| `attach_adapters(lm, rank, seed, alpha)` · `make_adapter` · `adapter_target_names` | `infra/pg/relearn.py:281` · `:102` · `:92` | rank-512 hand-rolled adapter on every 2-D decoder linear |
| `train_adapter_qa(model, tok, dev, ex, *, lr, epochs, batch_size, warmup_ratio, seed, max_steps, micro_batch)` | `infra/pg/relearn.py:169` | the ONE trainer; **`max_steps` already supports the matched-train-CE arm (B)**; per-call recipe ⇒ per-arm recipe needs no new trainer code |
| `ladder_subset` · `dedup_against_eval` · `format_qa` · `shuffle_labels` · `LADDER_N` · `qa_item_hash` | `infra/pg/relearn.py:64/55/38/76/26/33` | ladder, dedup audit, QA format, EDL≈0 floor, alignment key |
| `mmlu_choice_logits(model, tok, dev, …, item_filter)` · `MMLU_REPO` · `WIKITEXT_REPO` | `infra/pg/text_eval.py:253` | the readout (per-item + hash) |
| `is_grid_subset` · `is_confirmation` · `mask_by` · `rank_auc` · `margin_per_item` · `brier_per_item` | `infra/pg/w16_probes.py` | discovery/confirmation split + secondary readouts |
| `build_before_after` · `build_random_after` · `hf_online_setup` | `infra/pg/diff_harvest.py` (used `w17_cell.py:124–172`) | decoder builders (pg + random) + offline→online HF |
| `w17_cell.py` main (`--decoder {pg,random,before} --arm {cap,retain,shuffled} --rank --n --seed --eval-split --lr --epochs --batch --warmup --decoder-seed --alpha --max-steps`) | `infra/aws_pg/jobs/w17_cell.py` | the cell unit — runs every arm; **two NEW passthroughs** (`--decoder before`, `--max-steps`) added this session, core path unchanged |
| `delta_eq` · `paired_arm_diff_s` · `per_seed_s` | `infra/pg/w17_verdict.py:70/28/59` | recompute δ_eq on this study's control cells; paired ΔS bootstrap; per-seed S (REUSED by `fairscratch_unblind`) |
| W17 frozen controls + banked pg cells | full controls `results/w17/controls_full.json` (S3 `w17_controls_a3`, sha256 `eb50b5…`) + `results/w17/metrics.json` + S3 `w17_cellsB_*` @ `0e71d06` | BEFORE/FLOOR per-item scale + `item_hashes` + the §6.0 reproduction target (`cell_S.cap_16k.S_seed_mean`) |

### NEW (written + validated this session 2026-06-21; verify present at freeze)

| component | location | what it does | gate status |
|---|---|---|---|
| `--max-steps` passthrough on `w17_cell.py` cap/shuffled arm | `infra/aws_pg/jobs/w17_cell.py` | lets Contrast B train the random arm to matched train-CE (`train_adapter_qa` already accepts `max_steps`); `-1`→epochs-driven default | §9.0(b) ✓ · offline ✓ |
| `--decoder before` arm on `w17_cell.py` | `infra/aws_pg/jobs/w17_cell.py` | runs adapters on the **intact pre-deletion decoder** (`pg_before`, already built in scope) for the §6.1 BEFORE-side rejection gate — one `elif` (the spec under-specified this; added pre-freeze) | offline ✓ (data path) |
| `fairscratch_recipe.py` — blind §6.1 scorer | `infra/aws_pg/jobs/fairscratch_recipe.py` (PURE control-plane, no GPU) | admissibility (CE ≤ min(ln4−0.30, `ce_pg`+0.15)) + rejection (BEFORE-side acc ≥ controls' `no_degradation_floor_bucket`) + selection (lowest CE, ties→fewest steps) → frozen recipe / INDETERMINATE / all-unsafe | §9.0(b) ✓ |
| `fairscratch_unblind.py` — aggregator + §6.4 verdict | `infra/aws_pg/jobs/fairscratch_unblind.py` (PURE control-plane) | `--mode preflight` (§6.0 gate) / `full`; paired ΔS_A/ΔS_B via `w17_verdict.paired_arm_diff_s`; δ_eq recomputed via `w17_verdict.delta_eq`; BH over m=2; mechanical §6.4 verdict; fills §11 grid | §9.0(a)+(d) ✓ |
| `fairscratch_offline_gate.py` — data-path gate | `infra/aws_pg/jobs/fairscratch_offline_gate.py` (PURE control-plane) | full w17_cell DATA path minus model-forward on live MMLU: reproduces controls' `item_hashes` order-exact (no drift), dedup audit, ladder/format — catches dataset drift before any GPU spend | run ✓ ALL PASS |
| `fairscratch_dryrun.py` — §9.0 weight-free gate | `infra/aws_pg/jobs/fairscratch_dryrun.py` | the four §9.0 logic checks (a–d) + recipe-key pairing | run ✓ ALL PASS |
| `fairscratch_figures.py` — F1/F2/F3 from JSON | `infra/aws_pg/jobs/fairscratch_figures.py` | the three figures (§10), weight-free | post-result |

> **Pre-freeze refinements (draft → freeze, NO decision-rule change):** (i) the §6.1 rejection
> gate runs on the NEW `--decoder before` arm (the intact `pg_before`); (ii) the rejection
> threshold is controls' banked `no_degradation_floor_bucket = 0.5026` — a frozen BEFORE-side
> control calibration read at the W17 SHA, not a contrast boundary (no firewall issue); (iii) the
> pg arm reproduces W17 at **α=1r=512** (the W17 frozen recipe; w17_cell defaults α=2r, so
> `--alpha 512` is passed explicitly — `memory/reference_adapter_alpha_scale_convention`) while
> the §6.1 scratch search fixes **α=2r=1024** (generous to scratch ⇒ conservative for
> H_construction); (iv) BEFORE/FLOOR per-item arrays + `item_hashes` come from the **full**
> controls `results/w17/controls_full.json` (S3 `w17_controls_a3`, sha256 `eb50b5…`; the committed
> `results/w17/controls.json` is a slim summary). The §6.4 verdict map, δ_eq construction, and
> admissibility gates are unchanged.

### Layering

Pure reusable cores (`relearn`, `text_eval`, `swap_back`, `w16_probes`, `diff_harvest`,
`w17_verdict`) stay weight-free-testable and unchanged. The orchestration additions are three
PURE control-plane modules (`fairscratch_{recipe,unblind,offline_gate}.py`) + one figures module
+ two `w17_cell` CLI passthroughs (`--decoder before`, `--max-steps`) — each gated by §9.0 / the
offline data gate before freeze.

---

### Definition-of-done checklist (research-spec)

- [x] Decision named; hypotheses make **opposite** predictions on one readout (§1); MDE is one
  cell a single researcher can run (§3.1); pre-mortem folded in (§1.3 "no dynamic range" row, §8).
- [x] Estimand's 5 attributes + the exact instrument, with a CI (§2); falsification table (§1.3);
  every threshold set on control/discovery data (§6); outcome-blind grid (§11).
- [x] Each claim has positive control + null/floor + shuffle (§5); discovery/confirmation split +
  promotion (k = 1 recipe + 1 decision cell) + BH-FDR (§7).
- [x] No baseline baked from prose — BEFORE/FLOOR + pg arm **recomputed from `results/w17` @
  `0e71d06`** (§0, §6.0); every cited signature verified against the tree (§13); instrument named
  in the estimand; reuse ledger present; weight-free dry-run gate specified (§9.0).
- [x] Own worktree + pinned/logged env + seeds; ephemeral zero-idle compute (§12); reproducibility
  via the §6.0 in-environment pg reproduction.
- [x] Fail-fast preflight is the first runbook step (§9.1); journal logs the prediction **before**
  the confirmation read (§9.3).
- [x] Registry + figure suite, each figure tied to a number + CI + null (§10); on-disk lineage +
  index; citations label-only under the firewall.
- [x] Independence/generation firewall stated (§0); no post-unblind rule swap; recompute-don't-
  snapshot (§0, Closeout discipline inherited).
- [x] A Minimum Decisive Experiment is named and simple (§3.1).
