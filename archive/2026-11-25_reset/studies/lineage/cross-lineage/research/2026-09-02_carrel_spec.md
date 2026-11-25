# CARREL — pre-registration: is BROCA's localized lesion a localized WEIGHT lesion?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

## 0. Status + provenance
PRE-FREEZE DRAFT 2026-09-02; frozen at the commit that carries this file together with the
passing dry-run (`python -m infra.pg.carrel_core`). Parent: BROCA (PR #130; artifact
`studies/lineage/cross-lineage/results/broca_metrics.json`, bound at commit 9637f472). Named for
Alexis Carrel (transplantation). Generation firewall: gemma-2 generation only; no numeric
comparison to any gemma-3 result. Every number in this document that is not a frozen rule is
read from `broca_metrics.json`; every result number will be read from this run's `metrics.json`.

## 1. Question, decision, hypotheses
**Question.** BROCA showed, with activation prefix-grafts, that the PaliGemma-2 install's deletion
of MMLU-MCQ is a localized late reader lesion: healthy residual state grafted at L ≥ 21 restores
the lost margin (R = 0.65 at L21, 0.96 at L22, 1.00 at L24+; R ≤ 0.06 for L0–14; transition band
L16–22). Is that lesion localized at the **weight** level — does copying the HEALTHY model's
weights for the band's layers into the BROKEN model, with no donor at runtime, bring MMLU back? And
does the fine-tune's own skill (vision) survive the transplant?

**Decision.** Nailed ⇒ the damage is a local weight change; a 7-layer weight patch is a repair
recipe, and the retention arm says whether the repair costs the fine-tune's skill (practical
axis). Distributed ⇒ activation-locality ≠ weight-locality for this pair: the prefix graft hid a
distributed weight change (consistent with BROCA's asymmetry — the broken prefix state poisons a
healthy suffix from L10 on), which sharpens NOETHER's format-drift question and retires the
"local repair" story for this pair.

**Hypotheses / killers (primary readout: R(config), the restored fraction of the lost margin).**
- **H_nailed:** healthy weights for layers [16,22] alone restore R ≥ 0.6, with the
  outside-lesion controls quiet. KILLED if R(band_16_22) < 0.6.
- **H_tail:** the band is insufficient but band + tail [16,25] restores ≥ 0.6. KILLED if
  R(band_16_25) < 0.6 or if R(band_16_22) ≥ 0.6 (then H_nailed).
- **H_distributed:** no contiguous band of ≤ 11 layers restores ≥ 0.6 (the activation-level
  locality is produced by a weight change spread across depth). KILLED by any band config ≥ 0.6.
- **H_module (secondary):** within [16,22], attention weights alone or MLP weights alone carry
  the restoration (R ≥ T for one module family). KILLED if both module-only configs are ≤ T.
- **H_norm (secondary):** the final norm alone carries it. KILLED if |R(head)| ≤ T.

**Exact identity to exploit (positive control of the instrument).** Healthy layers [0,L] inside
the broken model compute exactly BROCA's prefix-graft at L (identical embeddings, identical vision
path, identical layer weights and kernels). So `ctrl_0_15` MUST reproduce
`broca_metrics.json curve["15"].acc_patched` = 91/285 (R = 11/54 = 0.2037). Likewise healthy
[L+1,25] + final norm inside the broken model is BROCA's converse graft at L, so
`tail_norm_16_25` (exploratory) should read R ≈ 1 − D(15), bracketed by D(14) = D(16) = 1.0185.

## 2. Estimand + instrument identity
- Population: the 285 MMLU test items (first 5 per subject × 57, `cais/mmlu` "all"), the
  HELMHOLTZ-1/BROCA set, paired across models by `per_item_hash`. Vision: the first 200 rows of a
  seed-1337 shuffle of `lmms-lab/RefCOCO` split `testA` (e4_capability's `_eval_rows`).
- Contrast: R(c) = (acc_c − acc_after) / (acc_before − acc_after) for hybrid c, where the hybrid
  is the AFTER (broken) model with the config's parameter set overwritten by the BEFORE (healthy)
  model's tensors, run end to end (no hooks, no donor).
- Variable: MCQ letter accuracy from `text_eval.mmlu_blankimg` (blank gray-128 image, 5-shot,
  next-token argmax over the four letter ids, eager attention — the validated BROCA construction);
  content axis from `text_eval.mmlu_cloze(..., processor=proc)`; skill from RefCOCO acc@0.5 via
  `e4_capability._generate` + `_per_item_scores` (greedy, max_new_tokens 24, batch 8; validated
  in e4's preflight: the base decoder scores ≈ 0, PG2-pt ≈ 0.28 — recomputed here, not reused).
- Intercurrent events: a config is VOID unless, after restoring the snapshot, the model
  reproduces `acc_after` per item EXACTLY (wiring gate, every config); the run is VOID unless
  `none` == AFTER and `all` == BEFORE per item exactly (sanity identities).
- Summary: R with a paired item-bootstrap 95% CI (2000 draws, seed 1337); one item = 1/54 =
  0.0185 R.

## 3. Design (frozen roster, execution order) — MDE = band_16_22 vs the three controls
| # | config | healthy parameters copied | keys | role |
|---|---|---|---|---|
| 1 | none | nothing | 0 | sanity: must equal AFTER (80/285) |
| 2 | all | all 26 layers + embed + lm_head + final norm | 289 | sanity: must equal BEFORE (134/285) |
| 3 | ctrl_0_15 | layers 0–15 (whole) | 176 | control + BROCA R(15) replication |
| 4 | ctrl_2_8 | layers 2–8 | 77 | width-matched null outside the lesion |
| 5 | ctrl_6_12 | layers 6–12 | 77 | width-matched null outside the lesion |
| 6 | band_16_22 | layers 16–22 | 77 | THE contrast (BROCA band) |
| 7 | band_16_25 | layers 16–25 | 110 | band + tail |
| 8 | band_19_23 | layers 19–23 | 55 | narrower |
| 9 | band_14_24 | layers 14–24 | 121 | wider |
| 10–17 | solo_16 … solo_23 | one layer each | 11 | carriers |
| 18 | attn_16_22 | q/k/v/o + input/post-attention norms, layers 16–22 | 42 | module resolution |
| 19 | mlp_16_22 | gate/up/down + pre/post-feedforward norms, layers 16–22 | 35 | module resolution |
| 20 | head | embed + lm_head + final norm | 3 | readout-only (embed/lm_head are pair-identical by construction, so this is the final norm) |
| 21 | tail_norm_16_25 | layers 16–25 + head | 113 | EXPLORATORY: 1 − D(15) identity |
"Whole layer" = the 11 Gemma-2 tensors of `layers.i`: 4 attention projections, 3 MLP projections,
4 norms. Key counts are asserted by the dry-run for both transformers layouts. Every config is
followed by snapshot restore + the full-eval wiring gate. Cloze runs at `none`, `all` (the two
released halves) and at the best band; vision at AFTER, BEFORE and the best band.

## 4. Data
MMLU as in BROCA (same loader, same order, same hash recipe). RefCOCO testA rows selected by
`_eval_rows(REFCOCO_TASK, 200, 1337)`; n and the dataset id are recorded in `metrics.json`.
No discovery/confirmation split: the roster is fully pre-specified and each config is one number.

## 5. Controls (each gates a specific claim)
- Sanity identities (`none`, `all`): the transplant machinery + the pair are wired (exact per-item
  equality with the two released halves). Failure ⇒ whole run VOID (job aborts).
- Wiring gate after every config: restored model == AFTER per item. Failure ⇒ abort.
- Replication gate (`ctrl_0_15` vs BROCA R(15)): |R − 11/54| ≤ 2/54. Failure ⇒ the hybrid and
  the graft are NOT the same forward; reported as MECHANISM-MISMATCH on the result's first line,
  every downstream claim carries the flag.
- Outside-lesion width-matched nulls (`ctrl_2_8`, `ctrl_6_12`) + `ctrl_0_15` define the null band.
- Vision dynamic-range gate: AFTER − BEFORE ≥ 0.15 on RefCOCO (e4's frozen GATE_MIN_RANGE), else
  the retention arm is VOID.

## 6. Frozen decision rules (set before any hybrid exists; live in `carrel_core.py`)
- null band = max |R| over {ctrl_0_15, ctrl_2_8, ctrl_6_12}; T = max(2 × band, 0.10).
- **nailed** ⟺ R(band_16_22) ≥ 0.6 ∧ R(band_16_22) ≥ T ∧ band ≤ 0.30.
  The instruction's literal clause "all three controls ≤ T" cannot fail (T ≥ band ≥ every
  control), so it is reported but not binding; the binding control clause is the ceiling
  band ≤ 0.30 (no control restores more than half the bar). R(band_16_22) ≥ 0.6 with band > 0.30
  ⇒ **VOID-CONTROLS**.
- **band-plus-tail** ⟺ R(band_16_22) < 0.6 ∧ R(band_16_25) ≥ 0.6. **distributed** otherwise.
- carrier ⟺ solo R ≥ T. Module family carries ⟺ its R ≥ T.
- best band (for cloze + vision) = argmax R over the four band configs; ties → narrowest, then
  earliest start.
- retention F = (v_hybrid − v_before)/(v_after − v_before); VOID if the range < 0.15;
  repair-without-loss ⟺ F ≥ 0.8. Reported with its item bootstrap (draws with range < 0.15 dropped
  and counted).
- Cloze at the best band: R_cloze reported descriptively with CI (no verdict weight).

## 7. Statistical plan
Paired item-bootstrap (2000, seed 1337) for every R and F; no multiplicity correction is needed
for the verdict (one pre-specified contrast); the eight solo layers are reported individually with
CIs, and "carrier" is a per-layer frozen threshold, not a selection.

## 8. Threats-to-validity
| threat | effect | mitigation |
|---|---|---|
| kernel nondeterminism across forwards | wiring gate spuriously fails | gates use exact per-item equality as BROCA's self-patch gates did (they passed); a failure aborts and is reported, never tolerated |
| tied embed/lm_head | double copy / storage aliasing | both keys copied from the same source; pair-identity of embed and lm_head asserted; tie status recorded |
| transplant leaks into other keys | wrong object measured | missing/unexpected key sets asserted on every load; per-key `torch.equal` after transplant AND after restore |
| `state_dict()` returns references | snapshot silently mutates | snapshot is `clone().cpu()` |
| `ctrl_0_15` inflates the null band (BROCA says R(15) = 0.20 ⇒ T ≈ 0.41) | carrier bar conservative | rule kept as frozen; every R reported raw with CI |
| vision anchors measured under eager attention (e4 used sdpa) | anchors differ from e4's | anchors recomputed in-run; e4's number is never used |
| 54 lost items ⇒ coarse R | wide CIs | one item = 0.0185 R; CIs on everything |
| best-band selection is data-dependent | mild optimism on the cloze/vision follow-ups | selection rule frozen (§6); follow-ups are descriptive |

## 9. Runbook + session plan
One job (`infra/aws_pg/jobs/carrel_transplant.py`), one session. Order: pair build + anatomy
bind → snapshot → baselines ONCE → roster in table order (sanity → controls → band → solos →
modules → head → exploratory), each with restore + wiring gate → verdict → cloze ×3 → vision ×3.
`metrics.json` is rewritten after every config. If the job dies, the re-run recomputes everything
(one eval ≈ 30 s; nothing is reused across runs). Launch: `pg run ... --type
g6e.2xlarge,g6e.xlarge,g6e.4xlarge,g6e.8xlarge --s3-prefix results/carrel_transplant
--budget-min 240`; Vast.ai `infra/vast/h2` fallback only if every type is dry. Monitors via
`pg watch` / `pg reconcile`. Unblind once, fill §11 whatever lands.

## 10. Artifacts
`s3://pg-lineage-769063704696/results/carrel_transplant/out/metrics.json` (copied into the repo as
`studies/lineage/cross-lineage/results/carrel_metrics.json`), journal
`2026-09-02_carrel_journal.md`, result `2026-09-02_carrel_result.md`.

## 11. Prediction grid (filled at unblind)
| readout | H_nailed | H_tail | H_distributed | OBSERVED |
|---|---|---|---|---|
| none / all sanity | 80/285, 134/285 exact | same | same | [ ] |
| ctrl_0_15 replication | 91/285 (R 0.204 ± 0.037) | same | same | [ ] |
| ctrl_2_8, ctrl_6_12 | ≤ T | ≤ T | ≤ T | [ ] |
| R(band_16_22) | ≥ 0.6 | < 0.6 | < 0.6 | [ ] |
| R(band_16_25) | ≥ 0.6 | ≥ 0.6 | < 0.6 | [ ] |
| R(band_19_23), R(band_14_24) | narrow ≥ T; wide ≥ 0.6 | wide < 0.6 | both < 0.6 | [ ] |
| carriers (solo R ≥ T) | ≥ 1 | 0 | 0 | [ ] |
| attn-only / MLP-only | one ≥ T | both ≤ T | both ≤ T | [ ] |
| head (final norm) | ≤ T | ≤ T | ≤ T | [ ] |
| tail_norm_16_25 (exploratory) | ≈ 1 − D(15) | ≈ 1 − D(15) | ≈ 1 − D(15) ≈ 0 | [ ] |
| cloze at best band | partial–full | partial | ≈ none | [ ] |
| vision retention F at best band | reported | reported | reported | [ ] |

## 12. Budget + reuse ledger
≈ 44 MCQ evals × 30 s + 3 cloze + 3 vision + load ≈ 45–60 min on one L40S ≈ $1.5–2.5 (cap $8).
REUSED (verified against the tree at 9637f472): `diff_harvest.build_before_after(device,
pg_key="PG", attn_impl="eager")`, `gemma_scope.resolve_gemma2_layers`, `text_eval.mmlu_blankimg`,
`text_eval.mmlu_cloze(processor=...)`, `broca_core.restoration_fraction/threshold`,
`e4_capability._eval_rows/_generate/_per_item_scores/_boot_ci`, `battery_tasks.REFCOCO_TASK`.
NEW: `infra/pg/carrel_core.py` (key partition, roster, bootstrap, frozen rules, dry-run),
`infra/aws_pg/jobs/carrel_transplant.py` (the runbook).
