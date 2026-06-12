# SAV-B — does representation overlap predict latent relearnability? (pre-registration, DISCOVERY-grade)

> **Status: PREREG (DISCOVERY-grade by §7 pre-commitment — n ≈ 13 units; only large effects
> detectable; labeled DISCOVERY regardless of outcome). The analysis plan below is frozen
> BEFORE any outcome–predictor join; freeze tag `sav-b-pred-prereg` after the critic pass.**
> Provenance: 2026-06-12, worktree `../ntm-frozen-gemma-sav`, branch `sav/lineage-savings`
> (SAV-A sealed, PR #72). Parent: program spec §7 arm B; SAV-A frozen artifacts (chain
> outcomes + recipe E); N5C cached cloud metrics
> (`s3://…/results/n5c_ft_cloud/out/n5c_cloud.json`, 24 members).

## 1. Question + hypothesis

H_repr-predicts-latent: representation overlap predicts relearn cost beyond weight-space
baselines (L2, linear-mode-connectivity). Killed iff representation metrics add no
out-of-sample (LOO) predictive power over the baselines.

## 2. Units, outcome, predictors (all frozen here)

- **Units (13):** the chain {PG1, π0, π0.5} (outcomes REUSED from SAV-A's frozen
  confirmation cells, seed-mean) + a **pre-named stratified N5C subsample of 10** (every
  2nd of the 24 official `google/paligemma-3b-ft-{task}-224` checkpoints ranked by cached
  `frob_dW_total`, then dropping the 2 mid-rank picks aokvqa-mc and widgetcap for budget):
  rsvqa-lr, okvqa, stvqa, science-qa, nlvr2, tallyqa, cococap, gqa, coco35l, refcoco-seg.
  All Gemma-1 (firewall-clean).
- **Outcome.** `S_recover` at **n* = 16k (primary; maximal dynamic range)** and 1k
  (secondary), r = 512, adapter seed 1337 (single seed — DISCOVERY), SAV-A's frozen
  recipe E (lr 1e-5 × 3 ep × α=r, micro-batch 2), aux-train ladder subsets, confirmation-
  half eval through the Gemma-1 swap-back shell, SAV-A controls-a2 scale arrays.
  *(Deviation from spec §7's {1k, 8k}: 16k replaces 8k so the chain outcomes are the
  SAV-A frozen cells verbatim instead of fresh trainings — disclosed.)*
- **Predictors (per unit):**
  baselines — (i) `L2_base` = ‖W_unit − W_base‖_F over the decoder probe scope (NEW,
  cheap); (ii) `LMC_barrier` = acc(midpoint shell) − ½[acc(base shell) + acc(unit shell)]
  on the MMLU grid bucket (NEW; one extra eval);
  weight-cached — (iii) `a64` = cached `A['64'].a_pooled_full`; (iv) `rhoL` = cached
  `rhoL_enrichment` (chain values: π0's from the cached `pi0_member`; PG1 has no ΔW₂ — its
  cached pair is recorded as missing and imputed by the column median, disclosed);
  representation — (v) `overlap` = mean cos² principal angles between the top-16 right
  singular subspaces of layer-9 hidden states (64 fixed wikitext-2 prompts, the same
  prompt list for every unit, shell forward) unit-vs-base (W8-style, NEW).
- **Analysis (frozen):** Spearman rank correlation of each predictor vs the primary
  outcome (bootstrap-over-units 95% CI, 2,000 draws, seed 1337); LOO linear regression
  R² of {L2, LMC} (baseline model) vs {L2, LMC, overlap} (augmented); **supported iff
  ΔLOO-R² > 0 AND overlap's LOO permutation p < 0.10** (units permuted, 2,000 draws —
  lenient threshold, DISCOVERY); killed otherwise. Cached-metric models reported as a
  second comparison family (descriptive). Effect sizes + CIs reported regardless.

## 3. Controls + threats

Unit-extraction gates = the swap-back shell's strict gates (every unit); n0-style check:
each unit's unprobed bucket acc recorded (the manifest VLAT-like drain replicates across
the cloud or not — descriptive texture). Threats: n = 13 (only large effects; DISCOVERY
label is the mitigation); single adapter seed (SAV-A seed spreads at 16k were ≤ 0.05 on
the chain — pointer); recipe selected on BASE (uniform across units); overlap layer/rank
choice (layer 9 of 18, top-16) frozen here pre-outcome; imputed cached pair for PG1.

## 4. Jobs + budget

`savb_unit.py` (one N5C unit: extract → predictors → r512 × {1k, 16k} trainings →
confirmation evals → row), `savb_chain_predictors.py` (chain units: predictors only),
`savb_analyze.py` (pure; the frozen analysis; truth-table-tested LOO/permutation
machinery). Budget: 10 units × (16k train ~75′ + 1k train ~5′ + 2 confirmation evals
~22′ each + grid/midpoint/overlap predictors ~20′) ≈ **24–28 GPU-h** + chain predictors
≈ 1 (over the spec's 12–18 — the 16k-for-8k swap buys frozen-artifact reuse at the cost
of longer trainings; disclosed). Two g6e.2xlarge pipelines (5 units each; chain
predictors appended to pipeline A); exact 32-vCPU G-quota fit.

## 5. Dry-run + wiring gates (run pre-freeze, all green 2026-06-12)

- `tests/test_savb.py` 8/8: overlap identity/orthogonal/shared-structure truth table,
  L2/midpoint dtype + key-mismatch fail-loud, LMC sign, Spearman, LOO truth table
  (signal Δ>0.3 p<0.05 / noise p>0.10), tiny-n fail-loud.
- Offline wiring gate: compile + import surface + frozen controls keys (recipe E
  lr 1e-5 × 3 ep × batch 8, conf n=7,453, grid n=1,904, base grid acc 40.97) +
  48 confirmation cell files + 24 cloud members reachable.
- Analyzer end-to-end dry-run on synthetic N5C rows + REAL chain cells + REAL cloud
  (fake outcomes — no unblind): join, imputation, LOO, permutation all execute; random
  predictors → KILLED path (correct).
