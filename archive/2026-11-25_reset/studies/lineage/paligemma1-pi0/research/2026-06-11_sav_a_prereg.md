# SAV-A — savings along the lineage gemma-2b → PG1 → π0 → π0.5 (pre-registration)

> **Status: FROZEN PREREG v2 (post harness-critic fold — 1 FATAL / 3 MAJOR / 11 MINOR, all
> folded; fold table in the journal entry of 2026-06-11).**
> Freeze tag: `sav-a-lineage-savings-prereg`. Frozen at: **2026-06-11T18:55Z**, tagging the
> commit containing this header. Gate evidence: 141/141 weight-free tests (incl. the §1
> truth table with per-test voiding, strict hop-1, items+seeds widening, δ_AUC scaling);
> ledger verified programmatically; GPU preflight a2 GREEN with EXACT cross-study
> reproduction (BASE-shell 40.97 vs VLAT 40.97, |Δ| = 0.00; extraction SHAs pinned
> PG1 35e4f46 / π0 25c379b / π0.5 7de6639-sealed; r=512 realized-length smoke 30.7 GiB);
> controls→PG1-cell wiring smoke GREEN 2/2 (`results/sav_smoke_a1`). No π-side contrast
> number exists.
>
> **Provenance.** Written 2026-06-11 on worktree `../ntm-frozen-gemma-sav`, branch
> `sav/lineage-savings`, base `w17/recovery-surface @ f5e48d6` (W16+W17 sealed; PRs #69/#71).
> Parents: program spec §7 (instantiated here), W17 result+critics (harness validated;
> recipe-search discipline inherited as PROCESS, never as numbers), W16 re-scope (binding:
> continuous readout, rank-AUC secondary, dispersion guidance), VLAT result docs
> (manifest-capability drain along the chain — the question SAV-A re-asks at radius > 0).
> Code surfaces in §9 verified against this tree at draft; re-verified at freeze.
> **Firewalls:** all-Gemma-1 (18L); no Gemma-2/W17 number enters any rule (the W17 recipe is
> a starting CANDIDATE re-validated on SAV's own positive control; W17 δ/thresholds never
> imported). Baseline discipline: comparators recomputed into `results/sav/controls.json`.

---

## 1. Question, hypotheses, falsification

VLAT showed *manifest* text capability draining to floor along the deployment chain. Is the
**latent** capability (relearnability at fixed budget) conserved, consumed, or already
collapsed — the first such measurement on a production robot-policy lineage?

Primary family (m = 6, BH q = 0.05; all statistics defined in §6):

| # | test | contrast |
|---|---|---|
| T1 | sav-PG1 | savings(PG1) > 0 (one-sided) |
| T2 | sav-π0 | savings(π0) > 0 (one-sided) |
| T3 | sav-π0.5 | savings(π0.5) > 0 (one-sided) |
| T4 | drop-1 | savings(PG1) − savings(π0) (two-sided) |
| T5 | drop-2 | savings(π0) − savings(π0.5) (two-sided) — the KI-recipe contrast, reported regardless |
| T6 | drop-total | savings(PG1) − savings(π0.5) (two-sided) |

| hypothesis | supported iff | killed by |
|---|---|---|
| **H_conserved** | T1∧T2∧T3 significant AND T4∧T5∧T6 ns with CIs ⊂ ±δ_pair (qualified bounded-difference on the equality legs) | any drop significant, or any level test failing |
| **H_consumed** | T6 significantly positive AND point ordering monotone (sav PG1 ≥ π0 ≥ π0.5) AND T1 significant | T6 ns, or non-monotone points, or PG1 itself at floor |
| **H_collapsed** | T2 ns ∧ T3 ns with both CIs ⊂ ±δ_level (π-policies at the no-prior floor), regardless of T1 | either policy's savings significant |
| indeterminate | any other pattern — reported as such, never spun | — |

**Precedence (pre-registered):** the patterns can co-fire when a monotone decline reaches
the floor by π0 (T1 sig, T6 sig, T2∧T3 ns-inside). Evaluation order: **H_collapsed first**
(with a "consumed-to-floor" qualifier recorded when T6 is also significant), then
H_consumed, then H_conserved, else indeterminate. Mechanical in `sav_verdict.py`,
truth-table-tested.

Registered expectation (weak, from W17's hop-1-of-Gemma-2 verdict label only — no number
crosses): savings exist at PG1; the π hops are the open question. Mutually exclusive by
construction on the same readout; the program's §1 grid takes whichever lands.

## 2. Estimand + instrument

- **Population.** MMLU test (14,042) loaded by the instrument; `per_item_hash =
  sha1(question[:64])[:12]`; halves by parity (`subset_by_hash`: discovery even,
  confirmation odd, sealed); grid bucket = `is_grid_subset` (2/7 of evens) for discovery
  evals. SAME machinery as W16/W17 (item split is system-independent; the VLAT-era
  `split_bucket` salt convention is NOT used — pinned here to keep one convention,
  disclosed).
- **Units.** A cell = {checkpoint c ∈ {base, PG1, π0, π0.5, random(1337)}, n ∈ ladder,
  adapter seed}. Model under eval/training = the **Gemma-1 swap-back shell**
  (`vlat_swapback.load_swapback_model`: base gemma-2b embed/head + checkpoint decoder via
  `build_swapback_sd`; checkpoint decoders from `vlat_retention._extract_decoder` — PG1 LM
  tower, π0 `pi0_port.remap_backbone_lm`, π0.5 sealed S3 decoder or fresh remap, pinned at
  preflight). Adapters: `relearn.attach_adapters` r=512, α=r, fp32 masters, on the shell's
  decoder scope (2-D, embed/lm_head excluded). Trainer: `relearn.train_adapter_qa`
  (micro-batch 2), ONE recipe frozen on SAV's own positive control (§5).
- **Data ladder.** n ∈ {256, 1k, 4k, 16k} (the W17 ladder minus n=64, which showed nothing
  anywhere; disclosed deviation from the spec's 6-point axis), `relearn.ladder_subset`
  (nested, RNG-free), aux-train deduped vs eval hashes.
- **Scale (per spec: the system's OWN anchors).** S_recover(cell) = `s_text(adapted,
  BASE-shell, FLOOR-shell)`: BASE = raw gemma-2b through the shell (its own ceiling);
  FLOOR = random decoder seed 1337 (scale-matched Gaussian, `_random_decoder_sd`). Frozen
  per-item arrays from `sav_controls`.
- **Summary measures.** Per checkpoint: `savings(c) = AUC_log2n[S_c] − AUC_log2n[S_random]`
  on the confirmation half — trapezoid over the 4-point ladder of seed-mean per-item S;
  computed per bootstrap draw over **items AND seeds** (one shared item-index resample
  across every cell PLUS a per-draw seed-resample-with-replacement inside each cell before
  seed-averaging — the spec §7 "items and seeds" contract, closing the W17-M5 gap; harness
  critic M2 fold); den ≤ 0 dropped + counted ≥50%; `n_half(c)` reported with CI in BOTH interpolation spaces (the W17 critic
  lesson, frozen here). Secondary (separate BH family, m = 3, labeled): rank-AUC level
  tests at 16k (c vs random) on binding-seed logits. Margins/Brier/spread + wikitext ppl at
  16k cells: descriptive.
- **Intercurrent events.** Cell = re-run unit, fresh prefix; non-finite loss HALTs;
  instance arch pinned g6e/L40S, `gpu` recorded per cell.

## 3. Design

- **Confirmation (decision) cells, pre-named:** {PG1, π0, π0.5, random} × n ∈ {256, 1k,
  4k, 16k} × seeds {1337, 1338, 1339} = **48 cells**, confirmation-half evals, read once
  into the aggregator. (The savings AUC needs the full ladder per checkpoint — unlike W17,
  the curve IS the estimand, so all ladder points are decision cells; base is NOT trained —
  it anchors the scale and the recipe.)
- **Discovery pass (single seed, bucket):** same 16 cap-cells + 4 random + n=0 rows —
  comparators NAMED (critic m9, both APPROXIMATE): random-n0 bucket acc vs the controls
  FLOOR bucket mask (|Δ| ≤ 1.0 pt); PG1-n0 bucket acc vs the VLAT-cached PG1 number
  (`checkpoints.PG1.mmlu_acc_pct`, by pointer; |Δ| ≤ 3.0 pt — bucket-vs-full sampling
  slack). Runs BEFORE any confirmation cell. Confirmation manifests are GROUPED BY
  CHECKPOINT per instance (one π0.5 sealed-decoder download per instance, not per cell).
- **Why decisive.** The random ladder makes savings meaningful at matched budget (the W17
  scope sentence applies verbatim and is pre-folded here: this is a relearning-cost
  contrast at the frozen recipe, not a trainability bound); the three-way ordering test
  excludes two hypotheses on one readout.
- **MDE.** {PG1, π0, random} × {1k, 16k} × 3 seeds — decides conserved-vs-consumed-vs-
  collapsed coarsely; the rest is the curve.

## 4. Data

`cais/mmlu` all (aux-train pool re-deduped vs eval hashes at controls; counts reported);
wikitext-2 ppl read at 16k cells only (descriptive). Model provenance pinned at preflight:
repo SHAs for gemma-2b / PG1 / lerobot pi0_base / pi05 source + the sealed-π0.5-decoder S3
sha if used. No other data.

## 5. Controls (frozen into `results/sav/controls.json` before any π-side contrast)

| control | gate |
|---|---|
| runtime preflight | (i) shell instrument validity: BASE-shell full-split `mmlu_choice_logits` reproduces the VLAT-cached base number within 1.0 pt (cross-study INSTRUMENT check on the same system — number cited from `results/vlat/metrics.json` by pointer, recomputed never transcribed) + gemma-1 tokenizer letter-ids single-token assert; (ii) extraction gates: PG1/π0/π0.5 decoders load strict-clean into the shell, finite capped evals, repo SHAs pinned; (iii) trainer smoke on BASE-shell (r=512, n=64, zero-delta + finite + r=512 mem fit at REALIZED long prompts — the W17 OOM lesson: smoke uses the n=16k subset's longest-prompt batch) |
| recipe freeze (positive control, BASE-shell) | W17-winner candidate (lr 5e-6, 1 ep, α=r) first, the pre-stated W17 ladder as fallback search; gates: fit (last-epoch CE ≤ 0.8) AND one-sided no-degradation (BASE bucket ≥ unprobed − p95 halfwidth). 3 seeds; these double as δ band sources |
| floors | FLOOR-shell full-split (seed 1337; 1338/1339 bucket context); BASE/FLOOR full-split logit runs = the frozen scale arrays; denom > 0.05 on bucket AND confirmation |
| δ bands | δ_level = δ_pair = p95 of the per-draw pooled MAX \|seed-pair ΔS\| at the band-source cells {random×3 seeds @ {1k, 16k} bucket, positive control×3 @ 16k bucket} — the W17 `delta_eq` construction reused verbatim (max-statistic, documented). UNIT NOTE (critic M1a resolution): for the CI-⊂-±δ equivalence legs the band is scaled to the savings-AUC noise scale as **δ_AUC = ‖w‖₂ · δ_S** with ‖w‖₂ the normalized trapezoid-weight norm (`sav_verdict.auc_weight_l2` ≈ 0.53 for this ladder) — the iid-seed-noise mapping; the per-cell SPREAD guard keeps raw δ_S (unit-consistent there). Residual approximations (bucket→confirmation transfer; single-n sources extrapolated to n=256/4k) disclosed in §8; equivalence-supported branches carry qualified weight |
| contamination | dedup audit counts; ladder hashes |
| item identity | every eval's hashes == controls'; HALT |

## 6. Frozen decision rules

Statistics: savings(c) per §2, paired shared-index item bootstrap (≥2,000) of seed-mean
ladders; T1–T3 one-sided p = (1+#draws≤0)/(1+N); T4–T6 two-sided percentile-inversion;
BH q = 0.05 over m = 6; `p_adj ≤ q` rejects. Verdict mapping per the §1 table, mechanical,
with CI-inclusion (⊂ ±δ_AUC) for every equivalence leg; seed-instability rule: per-cell
spread (max−min per-seed S) > δ_S ⇒ the tests using that cell are non-results, evaluated
PER-TEST (a non-result test fails any branch condition that needs it; branches not using it
are unaffected; verdict = "non-result" only if all six are voided; otherwise an untaken
pattern reports "indeterminate (instability-touched)") — critic M3 resolution, truth-table
tested. H_consumed requires STRICT savings(PG1) > savings(π0) at hop 1 (spec §7 wording
restored; critic m10). No post-unblind rule swap; mis-specifications disclosed. The aggregator is a control-plane script over
banked rows (the W17 pattern), with its metrics finalization COMMITTED (W17 m7 lesson).

## 7. SAP

As W17 §7 (shared-index engine, den≤0 discipline, 3 seeds at decision cells, DISCOVERY
tags). Honest-power note: 4 checkpoints × 4-point ladders; only large ordering effects are
detectable on the drops (T4–T6) — the level tests (T1–T3) are the well-powered legs.

## 8. Threats (rows beyond the program table)

| threat | mitigation / disclosure |
|---|---|
| recipe selected on BASE favors text-closer checkpoints (selection-on-sibling, W17 M2) | scope sentence pre-folded (§3); per-checkpoint train CE reported per cell; ln4-floor check per arm in the result doc |
| π0/π0.5 action-expert contamination in extraction | `assert_no_action_expert` + strict-clean shell load + VLAT extraction precedent; SHAs pinned |
| 0-shot-train/5-shot-eval gap | uniform across checkpoints; absolute S conservative; disclosed |
| single FLOOR draw | 1338/1339 bucket context; disclosed |
| curve-AUC sensitivity to the 4-point ladder | n_half reported alongside; ladder pre-named; no post-hoc point dropping |
| cross-study instrument drift (VLAT-cached base number) | preflight gate (i) is exactly this check; tolerance 1.0 pt — MEASURED |Δ| = 0.00 at preflight a2 |
| δ source extrapolation (sources at {1k,16k} gate spreads at 256/4k too; bucket→confirmation transfer) | disclosed (critic m6); rejection legs unaffected; equivalence legs already qualified |
| eager attention as the instrument (VLAT parity; the cached-number gate was produced under eager) | deliberate; cost impact in §12 — eval throughput ≈ W17's, NOT 2× lighter |
| bf16 batch-composition numerics (filtered vs masked) | identical construction across arms; n=0 gate APPROXIMATE by design |

## 9. Reuse ledger (verify at freeze) + runbook

| surface | status |
|---|---|
| `vlat_swapback.{build_swapback_sd, load_swapback_model, prefix_decoder_sd, assert_no_action_expert}`; `vlat_retention._extract_decoder` + `pi0_port.remap_backbone_lm` | REUSED (VLAT, Gemma-1 shell) |
| `relearn.*` (ladder/dedup/adapters/trainer micro-batch), `w16_probes.{mask_by, predicates, _boot_draws, bh_fdr, rank_auc, margin/brier}`, `text_eval.mmlu_choice_logits` | REUSED (W16/W17 lineage, tags) |
| `w17_verdict.{seed_mean_items, per_seed_s, delta_eq}` | REUSED; savings-AUC + ordering verdicts are NEW pure functions (`sav_verdict.py`) with planted-array truth-table tests green BEFORE freeze (all §1 branches + instability + indeterminate) |
| `jobs/sav_{preflight,controls,cell,unblind}.py` | NEW — thin wrappers (cell = w17_cell pattern with checkpoint arg); written + wiring-smoked pre-freeze |
| `results/vlat/metrics.json` (cached base number) | REUSED as preflight reproduction target (pointer, not transcription) |

**Execution order:** 0. dry-runs green (incl. sav_verdict truth table) → 1. jobs written →
2. GPU preflight + wiring smoke → 3. **freeze tag** → 4. controls (recipe freeze on BASE;
floors; δ bands) → 5. discovery pass → 6. confirmation cells (48, manifest-batched,
g6e-pinned) → 7. aggregator ONCE → figures → result → result critic → fold → program §1
grid row + SAV-B gate.

## 10–12. Artifacts, prediction grid, compute

Artifacts: `results/sav/{controls,metrics}.json` slim + sha-pinned S3; figures
`paligemma1-pi0/figures/sav_figures/` (headline: 4 savings curves + random, bands overlaid);
journal `2026-06-11_sav_a_journal.md` (live). Prediction grid: the §1 table, filled at
unblind. Compute (critic m5 correction: per-token FLOPs ≈ parity with PG2 and the shell is
EAGER-pinned, so W17's measured rates are a LOWER bound, not a 2×-discounted one):
discovery ≈ 4–6 GPU-h; confirmation 48 cells ≈ 11–16 (manifests grouped by checkpoint);
controls ≈ 3.5–5; preflight ≈ 1.5 (done); recipe search only on HALT (+3).
**Total ≈ 20–28 GPU-h** (spec §7 arm-A envelope 20–30).
