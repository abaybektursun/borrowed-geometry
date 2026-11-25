# SAV-C — does representation-overlap predict relearnability WITHIN a fine-tune family, or only BETWEEN regimes? (the redemption-gauge resolution test)

**Pre-registration.** Successor to SAV-B (`2026-06-12_sav_b_result.md`). SAV-B is the program's **only
predictive discovery** and its **only plausible path to a practical win**: a cheap one-forward-pass
representation-overlap read (L9 subspace overlap vs the `gemma-2b` base) predicts the expensive
relearnability outcome S(16k) — *"is the deleted capability still latent / cheaply re-learnable?"* —
across 13 units (ρ=+0.61, ΔLOO-R²=+0.808, perm p=0.012). **But its own same-pass critic scoped it to
BETWEEN-REGIME separation:** all the predictive gain lives in the 3 low-overlap outliers (π0 0.505,
π0.5 0.488, refcoco-seg 0.615); within the saturated near-task cluster (10 units, overlap 0.82–0.84) the
gauge has **no detectable resolution**, and there is a large **empty gap in overlap (0.62–0.82)** with no
units. SAV-B's result doc names the pending requirement verbatim: *"a within-regime replication with more
intermediate-distance units."*

**This is that test.** It decides whether the program's one predictive instrument is a **usable
within-family reuse-triage tool** (a cheap screen that saves the ~2.4-GPU-h relearning probe per
checkpoint — `predictive ∧ novel ∧ practical`, the program's first bar-clear) or an **irreducibly coarse
between-regime separator** (bounding the discovery). It is the **redemption hypothesis's** decisive test
(the "blind" representational instruments certify *latent* relearnability even where they fail for
*manifest* capability — conceptual master §2-Manifest-vs-latent).

**Status: FROZEN 2026-06-24** (this commit). Confirmatory for the within-family resolution claim (§6 rule),
exploratory for the per-unit overlap values. The §6 decision rule + §11 grid are frozen as of this commit;
the new units' overlap/S(16k) are **NOT yet measured**.

**Generation firewall (BINDING).** Gemma-**1** only (`google/paligemma-3b-pt-224` family / `gemma-2b` base,
18L). The 13 SAV-B baseline units stay frozen; new units are measured by the **identical** instrument
(same `sav_controls_a2` recipe, r512, overlap method) so they are comparable by construction. Never diff
against the Gemma-2 studies.

---

## 0. Status + provenance
- **Type:** confirmatory (within-family resolution, §6) + exploratory (per-unit overlap discovery).
- **Worktree/branch:** `../ntm-frozen-gemma-redeem`, branch `science/redemption-gauge`. Substrate `main @ 31333b9`.
- **Parent docs (recompute every number from these artifacts, never from prose — baseline discipline):**
  SAV-B (`2026-06-12_sav_b_{prereg,result}.md`, `results/savb/savb_metrics.json` — the 13 frozen baseline
  units); SAV-A (`2026-06-12_sav_a_result.md`, the `sav_controls_a2` recipe + BASE/FLOOR arrays);
  forgetting-locus (`results/forget_locus/forgetting_locus.json` — per-ft general-ppl forgetting, the
  selection axis); the N5C cloud (`2026-06-02_n5c_cloud.json` — cached a64/rhoL/frob for all 24 ft).
- **Anchors to RECOMPUTE in-run (comparability gates, NOT baked):** the new units use the FROZEN
  `s3://pg-lineage-769063704696/results/sav_controls_a2/out/sav_controls.json` (assert
  `CONTROLS_OK=True ∧ recipe.FROZEN=True`); overlap method = `savb_unit.hidden_basis` (L9, top-16 right
  singular vectors, 64 fixed wikitext-test prompts) — identical to the 13. The 13 baseline rows are reused
  **verbatim** from `savb_metrics.json` (overlap 0.488–0.841, S(16k) 0.068–0.902).

## 1. Mission tie-in, question, hypotheses

**1.1 Mission tie-in.** The program established the field's cheap instruments are **blind** to the
full-rank computational rewrite (diagnostic). The open *redemption*: are those same instruments
nonetheless **predictive** of an outcome that matters for reuse — *latent relearnability* — making them a
cheap reuse-triage tool? SAV-B found YES but only between 3 coarse regimes. Whether the gauge resolves
*within* a fine-tune family is the difference between a publishable practical instrument and a 3-point
ordering. This is the program's highest-leverage open question and its only live path to the practical leg.

**1.2 The decision it informs.** A within-family positive ⇒ a validated cheap screen: read overlap
(one forward pass, minutes) instead of running the relearning probe (~2.4 GPU-h) to decide whether a
fine-tune's lost base-capability is cheaply recoverable — a measured compute win → reuse-triage. A
within-family null ⇒ the gauge is between-regime-only; reuse-triage by cheap representation reads is
**not** supported within a family, and the program's one predictive discovery is bounded (the practical
door narrows further). Positive and null lead to **different** program conclusions → worth running.

**1.3 Hypothesis tree + falsification table.** Let `overlap` = L9 subspace overlap (predictor), `S16` =
relearnability S(16k) (outcome), both measured identically to SAV-B. The **within-family set** `F` =
units with `overlap > 0.62` (frozen cut on the EXISTING data — excludes the 3 SAV-B outliers π0/π0.5/
refcoco-seg that carried all the between-regime signal). New units land wherever their overlap falls.

| ID | hypothesis | killed by |
|---|---|---|
| **H_within-resolution** | overlap predicts S16 WITHIN the family `F` (the gauge is a usable within-family triage tool) | within-`F` Spearman ρ CI brackets 0 **OR** within-`F` ΔLOO-R²(overlap \| l2,lmc) ≤ 0 **OR** perm p ≥ 0.10 |
| **H_between-regime-only** | overlap separates only the coarse regimes; within `F` it has no resolution (SAV-B's scoped reading replicates with the new units spreading overlap but not predicting S16) | within-`F` ρ CI excludes 0 with perm p<0.10 (⇒ resolution exists, kills this) |
| **H_saturated** | near-task fine-tuning leaves overlap saturated — the new units do NOT fill the 0.62–0.82 gap (all land in 0.82–0.84) → no within-family overlap spread to predict with | the new units' overlap range spans the gap (min new overlap < 0.78) ⇒ not saturated |
| **H_no-gauge** (boring confound) | overlap predicts nothing even between regimes once n grows (SAV-B was an n=13 fluke) | the full-pool (13+new) replication holds (ΔLOO-R²>0, perm p<0.10 on S16) |

**1.4 Discriminator.** The crucial readout is the within-`F` ρ(overlap, S16) once the new units populate
the 0.62–0.82 gap. H_within-resolution predicts a continuous overlap→S16 relationship inside `F`;
H_between-regime-only predicts a flat scatter inside `F` (the relationship is a 3-cluster step, not a
gradient). H_saturated predicts the new units never reach the gap (no spread to test). These make
**different predictions on one scatter** (overlap vs S16, within `F`).

**1.5 Pre-mortem (folded in).**
- *New units cluster at 0.83 (H_saturated) → no test.* Mitigation: **select new units by ΔW-Frobenius
  spread** (a cached predictor, `frob_dW_total` ∈ {5.4 … 192.8} across candidates) to maximize the chance
  of overlap coverage; report the achieved overlap range; H_saturated is itself a clean, informative
  outcome (the family is representationally saturated within near-task FT).
- *Small n (~16–19) → underpowered.* Mitigation: DISCOVERY-grade by §7 (lenient p<0.10, like SAV-B);
  permutation null + LOO-CV (out-of-sample, not in-sample fit); report CIs and power honestly; the new
  units roughly double the non-cluster coverage.
- *Selection-on-outcome bias.* Mitigation: units selected by `frob` (a cached PREDICTOR), frozen here
  BEFORE measuring overlap or S16 — never by the outcome S16 or by the overlap↔S16 join.
- *Incomparable units.* Mitigation: identical recipe (`sav_controls_a2`), rank (512, α=r=512 ⇒ scale 1),
  overlap method, eval (confirmation half) as the 13 — asserted in-run (controls hash + recipe.FROZEN).

## 2. Estimand (ICH E9 + instrument)
- **Population:** the PaliGemma-1 fine-tune family — the 24 `google/paligemma-3b-ft-*-224` N5C cloud; unit
  = the per-ft Gemma-1 LM decoder run in the swap-back shell. 13 measured (SAV-B), ~6 new (this study).
- **Treatment/contrast:** OBSERVATIONAL — no intervention; per unit, the cheap **overlap** predictor vs the
  expensive **S16** outcome. The test contrasts overlap's out-of-sample predictive power against (a) a
  permutation null and (b) the weight-space baselines (l2_base, lmc_barrier) — the SAV-B frozen rule.
- **Variable (per unit):** `overlap` (L9 top-16 right-SV subspace overlap with `gemma-2b`, `subspace_overlap`
  = mean cos² principal angles, one forward over 64 fixed wikitext-test prompts); `S16` = relearnability =
  `(acc_after − acc_floor)/(acc_base − acc_floor)` on MMLU confirmation half after relearning r512 adapters
  on n=16000 MMLU `auxiliary_train` examples (secondary `S1` at n=1000); cached covariates `l2_base`,
  `lmc_barrier` (in-job), `a64`, `rhoL`, `frob` (from the N5C cloud).
- **Intercurrent events:** (i) controls hash / recipe.FROZEN mismatch → ABORT (incomparable). (ii) a new
  unit's swap-gate / dedup fails (the savb_unit internal gates) → drop that unit, log, proceed (graceful
  degradation). (iii) <3 new units complete → report with reduced power, do not force a verdict beyond the
  data.
- **Summary measure:** within-`F` Spearman ρ(overlap, S16) with bootstrap CI; within-`F` ΔLOO-R² of adding
  overlap to [l2_base, lmc_barrier] with a permutation p (the SAV-B `delta_loo_perm`); plus the full-pool
  (13+new) replication of the same. The headline is the **within-`F`** statistic.
- **Instrument identity:** `savb_unit.py` (verbatim — overlap + r512 relearn + S, per new ft);
  `infra/pg/savb.py` (`subspace_overlap`, `topk_right_basis`, `boot_spearman`, `delta_loo_perm`,
  `l2_to_base`, `lmc_barrier`); `relearn.py` (`attach_adapters`/`train_adapter_qa`, α=r=512); the frozen
  `sav_controls_a2/out/sav_controls.json` (recipe + BASE/FLOOR + item hashes); `savb_metrics.json` (the 13
  baseline rows); `2026-06-02_n5c_cloud.json` (a64/rhoL/frob). **NEW:** `infra/aws_pg/jobs/savc_analyze.py`
  (the pooled within-family analysis, reusing `savb.py`) + its weight-free tests. **Per-unit alignment key:**
  the ft repo id (e.g. `paligemma-3b-ft-scicap-224`); MMLU items by `qa_item_hash`; per-item BASE/FLOOR by
  the controls' hashes.

## 3. Design
**3.1 MDE.** Run `savb_unit.py` (unchanged) on ~6 new PG1 fine-tunes selected to span ΔW-Frobenius (hence,
hopefully, overlap), pool their (overlap, S16) with the 13 frozen baseline rows, and run the frozen
within-family analysis. The within-`F` ρ + ΔLOO-R² decide H_within-resolution vs H_between-regime-only;
the new units' overlap range decides H_saturated; the full-pool replication guards H_no-gauge.
- **New units (frozen selection by `frob_dW_total`, the cached predictor):** **scicap** (frob 192.8, the
  extreme — likely a 2nd deep-change point), **vqav2** (38.3), **docvqa** (15.2), **screen2words** (11.9),
  **infovqa** (5.8), **ai2d** (6.4, near-zero/negative forgetter — a likely within-cluster anchor). This
  spans frob 5.4–193 to maximize overlap coverage of the 0.62–0.84 region. (If budget allows, **textcaps**
  5.4 and **rsvqa-hr** 7.2 are pre-named alternates, same selection rule.)
- **Why this and not a rank-floor finder / CONSUME:** the new units MUST stay at r512 to be comparable to
  the 13 baseline (a lower rank would make S incomparable), so the rank-floor finder cannot cheapen this
  experiment (it is a separate result). CONSUME (factorial re-fine-tuning) is not autonomy-robust. This MDE
  reuses the built harness on cached weights, every unit an independent self-terminating job (graceful
  degradation), ~14 GPU-h total.

## 4. Data
- **wikitext-2-raw-v1 test** (overlap prompts) — `savb.wiki_prompts` (first 64 stripped lines ≥200 chars,
  sha1-logged, ≤96 tokens); identical to SAV-B.
- **MMLU** (`text_eval.MMLU_REPO`, "all") — relearn from `auxiliary_train`, eval on the confirmation half
  (`w16_probes.is_confirmation`), deduped against eval — identical to SAV-B.
- **Models (pinned per-job via `HfApi().model_info`, no baked SHAs):** the 6 new
  `google/paligemma-3b-ft-*-224` + `gemma-2b` (overlap base) + the swap-back shell. The 13 baseline are NOT
  re-run (rows reused from `savb_metrics.json`).
- **Parity / contamination:** identical recipe + rank + overlap method + eval split as the 13 (controls
  hash asserted); the within-`F` cut (0.62) and selection (by frob) frozen before measuring the new units.

## 5. Controls (each gates a specific claim)
- **Frozen baseline (comparability):** the 13 SAV-B units, reused verbatim; new units measured with the
  identical instrument (controls hash + recipe.FROZEN asserted) → the pool is one comparable sample.
- **Permutation null (the predictive-signal gate):** shuffle the overlap↔S16 pairing (n_perm≥2000); the
  within-`F` ΔLOO-R² must exceed the permutation distribution (p<0.10). Beats-the-null, not beats-zero.
- **Weight-space baselines (overlap must ADD power):** l2_base + lmc_barrier (the SAV-B baseline set);
  also report frob. overlap is credited only via ΔLOO-R² over these (the cheap representation read must
  beat the cheap weight-space reads).
- **LOO-CV (out-of-sample):** all R² are leave-one-unit-out, never in-sample — guards winner's-curse.
- **Selection control:** units frozen by `frob` (cached predictor) before overlap/S16 — no
  outcome-dependent selection; report the achieved overlap range to adjudicate H_saturated.
- **Swap-gate / dedup (per-unit validity, inherited from savb_unit):** each unit's internal swap-back gate
  + MMLU dedup must pass or the unit is dropped (logged), not silently kept.

## 6. Metrics + frozen decision rules
Frozen on the EXISTING 13 + the frozen cut, before the new units are measured:
- **within-`F` set** = units with overlap > 0.62 (the 10 SAV-B cluster + PG1 + any new units landing >0.62).
- **Primary (within-`F`):** Spearman ρ(overlap, S16) with 95% bootstrap CI; ΔLOO-R² of adding overlap to
  [l2_base, lmc_barrier] with permutation p (`savb.delta_loo_perm`), on S16. Secondary on S1.
- **Naming rule (frozen):**
  - **H_within-resolution** iff: within-`F` ρ CI **excludes 0** (sign **positive**) AND within-`F`
    ΔLOO-R² **> 0** AND perm p **< 0.10**, AND the full-pool replication also holds (guarding H_no-gauge).
    ⇒ the gauge resolves within a family — a cheap reuse-triage screen (`predictive ∧ novel ∧ practical`).
  - **H_saturated** iff: the new units do NOT fill the gap (min new-unit overlap ≥ 0.78, so within-`F` has
    no new spread) ⇒ near-task FT is representationally saturated; within-family resolution is untestable
    on this family (report the overlap distribution; bound the gauge as between-regime-only by default).
  - **H_between-regime-only** iff: the new units DO spread (min new overlap < 0.78) BUT within-`F` ρ CI
    brackets 0 / ΔLOO-R² ≤ 0 / perm p ≥ 0.10 ⇒ the gauge is a coarse between-regime separator, no
    within-family resolution (SAV-B's scoped reading confirmed; the practical-triage reading falsified).
  - **H_no-gauge** iff: the FULL-pool replication fails (ΔLOO-R² ≤ 0 or perm p ≥ 0.10 on the 13+new) ⇒
    SAV-B's between-regime result does not even survive the larger n (retract the discovery's strength).
  - **INSTRUMENT_BROKEN** iff: <3 new units complete, or the controls/recipe comparability assert fails.
- **The cut 0.62** is set on the SAV-B data (the 3 outliers sit at 0.488/0.505/0.615; the cluster at
  0.82–0.84) and is frozen here; it is never re-chosen after seeing the new units.

## 7. Statistical analysis plan
- **DISCOVERY-grade** (§0): n≈16–19, single adapter seed for new units (chain units are 3-seed means as in
  SAV-B), lenient **p<0.10** — pre-committed, like SAV-B.
- **Bootstrap** (n_boot≥2000) for ρ CIs; **permutation** (n_perm≥2000) for ΔLOO-R² p. Seeds logged.
- **Effect-vs-null:** every claim is overlap's ΔLOO-R² over the weight-space baselines + vs the permutation
  null, never vs zero.
- **Robustness:** report within-`F` AND full-pool; S16 (primary) AND S1 (secondary); with/without the
  extreme-frob scicap (a one-unit leave-out, mirroring SAV-B's drop-cluster sensitivity).

## 8. Threats-to-validity
| threat | effect | mitigation |
|---|---|---|
| new units saturate at 0.83 (no gap-fill) | within-family untestable | select by frob-spread; report overlap range; H_saturated is a clean labeled outcome |
| small n underpowered | weak CI / false null | DISCOVERY-grade p<0.10; perm + LOO; honest power caveat; ~doubles non-cluster coverage |
| recipe/controls drift vs the 13 | incomparable pool | assert controls hash + recipe.FROZEN; identical rank/overlap/eval; ABORT on mismatch |
| single adapter seed (new units) | outcome noise | SAV-A 16k seed-spread ≤0.05 bounds it (inherited); chain units 3-seed; report |
| selection-on-outcome | inflated signal | frozen selection by frob (cached predictor) before overlap/S16 |
| overlap↔S16 both move with task-distance (confound) | "prediction" is just task-distance | the test is overlap's ΔLOO over l2/lmc (which also track distance) + within-`F` (distance-restricted) — overlap must add power *beyond* the weight-space distance proxies |
| MMLU as the sole relearned capability | scope | the claim is about MMLU-relearnability (the SAV-B object); stated as such, not "all capabilities" |
| cross-generation | firewall | Gemma-1 only; the 13 baseline + new units all Gemma-1; no Gemma-2 number enters |

## 9. Blind protocol + runbook (strict order)
0. **At freeze:** start `2026-06-24_savc_journal.md`; log the §11 grid predictions BEFORE any new-unit
   measurement; append at every milestone, never backfill.
1. **Weight-free dry-run (pre-freeze, §13):** the pooled-analysis logic on planted units — `delta_loo_perm`
   recovers a planted predictor and nulls on shuffled labels; the within-`F` cut selects the right rows;
   the new-unit row-extraction (from a synthetic `unit_*.json`) matches the `savb_metrics.json` schema;
   the comparability asserts fire on a wrong controls hash. No GPU.
2. **Fail-fast preflight (first GPU step, per new unit):** `savb_unit` reproduces a known anchor — the
   controls BASE/FLOOR load + the swap-gate passes + overlap is in [0,1]; abort the unit on fail.
3. **Run the new units** (independent self-terminating `pg` jobs, g6e.2xlarge — SAV-B's instance — fanned
   out ≤4 concurrent within the G-quota; reconciler-monitored; graceful degradation).
4. **Unblind once:** pool 13 baseline + completed new units; run the frozen §6 analysis; fill §11 whatever
   the result.
5. **Critic-before-belief:** independent adversarial audit against the artifact (is the within-`F` signal
   real or a single-unit artifact? is overlap adding power over l2/lmc or just tracking distance? is the
   0.62 cut honoring the freeze? selection bias?). Post-critic: regenerate figures if the verdict changes.

## 10. Artifacts + figures
- `savc_metrics.json` (the pooled 13+new rows + the within-`F` and full-pool analysis + the §6 verdict);
  per-new-unit `unit_<task>.json` (overlap/S16/predictors, savb schema); `run.log`.
- **Artifact registry** mapping every number/figure → script + input hash + DISCOVERY tag. On-disk lineage
  prereg→journal→result→figures; result fills §11; updates `RESEARCH_INDEX.md` + the lineage README (SAV-C).
- **Figures (each = a number + CI + null):** **F1** the overlap→S16 scatter — 13 baseline + new units,
  colored by {extreme-outlier / cluster / new}, the within-`F` region shaded, within-`F` ρ + CI in the
  title (the resolution chart). **F2** ΔLOO-R² of overlap over [l2,lmc] — full-pool vs within-`F`, with the
  permutation null band. **F3** the achieved overlap distribution (does the gap fill?) + the frob→overlap
  relationship (did the selection axis work).

## 11. Pre-registered prediction grid (filled at unblind)
| quantity | value |
|---|---|
| new-unit overlaps (scicap, vqav2, docvqa, screen2words, infovqa, ai2d) | |
| new-unit S16 | |
| overlap gap filled? (min new overlap < 0.78) | |
| within-`F` Spearman ρ(overlap, S16) [CI] | |
| within-`F` ΔLOO-R²(overlap\|l2,lmc) [perm p] | |
| full-pool ΔLOO-R² [perm p] (replication) | |
| scicap-leave-out within-`F` ΔLOO-R² | |
| **named verdict** | one of {H_within-resolution, H_between-regime-only, H_saturated, H_no-gauge, INSTRUMENT_BROKEN} |

## 12. Compute budget + references
- **~6 new units × ~2.3–2.5 GPU-h** (16k relearn ~75′ + 1k ~5′ + 2 confirmation evals + predictors) ≈
  **~14 GPU-h**, on g6e.2xlarge (SAV-B's instance; 8 vCPU ⇒ ≤4 concurrent in the 32-vCPU G-quota), self-
  terminating, reconciler-monitored. Analysis: ~0 GPU (CPU). NO new fine-tune training (relearning only).
- **References (claim-level cite-verified at freeze; predicted-by vs consistent-with):**
  - SAV-B (`savb_metrics.json` @ `2aa27a3`) — **predicted-by**: overlap predicts S16 between regimes; the
    13 baseline + the `savb_unit`/`savb.py` instrument this reuses; the within-family gap this fills.
  - SAV-A (`sav_controls_a2`) — **predicted-by**: the frozen recipe + BASE/FLOOR the new units must reuse.
  - forgetting-locus (`forgetting_locus.json` @ `4a44660`) — **consistent-with**: the per-ft forgetting
    spread; used only to select frob-spread units (not as an outcome here).
  - the redemption hypothesis (conceptual master §2-Manifest-vs-latent) — the named open direction this tests.

## 13. Reuse ledger + required pre-freeze gates
**REUSED (verify line-by-line against the tree at freeze):** `savb_unit.py` (whole job: `hidden_basis`,
overlap+L2+LMC, r512 relearn, S); `infra/pg/savb.py` (`subspace_overlap`, `topk_right_basis`,
`boot_spearman`, `delta_loo_perm`, `l2_to_base`, `lmc_barrier`, `wiki_prompts`); `relearn.py`
(`attach_adapters`, `train_adapter_qa`, `format_qa`, `dedup_against_eval`, α=r convention);
`swap_back.s_text`/`boot_s_text`; `text_eval.{mmlu_choice_logits, MMLU_REPO}`; `w16_probes.is_confirmation`;
the frozen `sav_controls_a2/out/sav_controls.json`; `savb_metrics.json` (13 rows); `2026-06-02_n5c_cloud.json`.
**NEW (this study):** `infra/aws_pg/jobs/savc_analyze.py` (pooled within-family analysis: read 13 baseline
rows + new `unit_*.json` + n5c cloud → the frozen §6 within-`F` + full-pool stats + verdict, reusing
`savb.py`) + weight-free tests `infra/aws_pg/tests/test_savc.py`. **No change to `savb_unit.py`/`savb.py`**
(run verbatim; `savb_analyze.py`'s hardcoded `==13` assert is NOT touched — SAV-C uses its own analyzer).

**Required pre-freeze gates:**
1. **Weight-free dry-run (§9.1)** — pooled-analysis logic on planted units; GREEN before freeze.
2. **Reuse ledger verified** line-by-line against the tree.
3. **Comparability check** — load the cached `savb_metrics.json` (13 rows) + confirm the `sav_controls_a2`
   controls object exists on S3 + the 6 new ft are in the n5c cloud with a64/rhoL/frob (done at spec time;
   re-assert in the analyzer).
