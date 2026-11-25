# BASELINES_VLAT.md — §9.0 recomputed comparators (VLAT)

> Discipline: every number here is **recomputed** via `text_eval` on the swap-back instrument, or a
> **cite-verified** published anchor — never transcribed from prose. `compute_baselines.py` is NTM-scoped
> (`per_length_err` only) and does **not** apply to text-eval anchors; these are computed by `vlat_retention`.
> Firewall: PG2 numbers are **label-only** and never enter this file.

## Published anchor (cite-verified — sanity target, NOT an exact reproduction target)

| anchor | value | metric | source (verified) |
|---|---|---|---|
| **Gemma-1 2B MMLU** | **42.3** | 5-shot, top-1 | arXiv:2403.08295 ("Gemma…") **Table 6**, Gemma 2B column; cross-checked on the `google/gemma-2b` HF model card. |

**The 51.3 trap (do NOT use):** `text_eval.py:147` `published=51.3` and `w11_preflight.py:37` are the
**Gemma-2** 2B number (arXiv:2408.00118) — the wrong generation for VLAT. VLAT re-anchors to **42.3**.

**Tolerance.** `text_eval.mmlu_accuracy` scores a single answer-letter token under a fixed prompt; the
report's 42.3 comes from Google's own 5-shot top-1 harness. They will not match exactly → the §9.2 gate
uses a **wide** tolerance (the measured base must land in the Gemma-1 ballpark, ≈42, clearly above the
random ~25 floor and clearly below the Gemma-2 51.3), not |Δ|≤3 against 42.3.

## Measured instrument anchors (recomputed; from the discovery retention run)

> Source: `vlat_retention --checkpoints base,PG1,floor` → `results/vlat_retention_disc/out/retention.json`.
> S_text(c) = (c − FLOOR)/(BASE − FLOOR); BASE → 1.0, FLOOR → 0.0 by construction.

Source: `s3://pg-lineage-769063704696/results/vlat_retention_disc/out/retention.json` (full MMLU n=14042,
floor-seed 1337). S_text CI = nonparametric item-bootstrap (4000 draws, seed 1337).

| symbol | checkpoint | extraction | MMLU acc_pct | wikitext ppl | S_text [95% CI] |
|---|---|---|---|---|---|
| **BASE** | base `google/gemma-2b` | shell direct (instrument ref) | **40.97** | 13.7 | 1.000 [0.934, 1.071] |
| **FLOOR** | random decoder (seed 1337) | std-matched Gaussian per 2-D matrix | **24.33** | 1.95e57 | 0.000 [−0.061, 0.058] |
| PG1 (discovery) | `google/paligemma-3b-pt-224` | language_model.model − embed | **27.35** | 413 | 0.182 [0.122, 0.239] |

FLOOR ≈ 24.33 (4-choice chance ≈ 25 ✓). PG1 retains only **~18%** of base reasoning — the VLM hop already
strips most free-standing text reasoning (calibration finding; not a sealed target). ppl ratios corroborate:
base 13.7 → PG1 413 (fluency badly degraded) → floor 1.95e57 (random garbage).

## θ_forget (calibrated on {base, PG1, floor}; FROZEN at §9.3)

- **Power gate (§6) PASS:** `MMLU_base − MMLU_floor = 16.64 pp ≥ 10 pp` → read on MMLU (no ppl fallback).
- **θ_forget = 0.10** on the **S_text** scale. Rationale: the measured FLOOR S_text 95%-CI upper bound is
  **0.058**; θ_forget = 0.10 sits ~0.04 above that band. `H_forget(c)` iff `S_text(c)` **upper-CI < 0.10**
  AND OOD/suppression rejected (ppl) → the checkpoint is statistically at floor. PG1 (upper-CI 0.239) does
  NOT meet this → weak-retain.

## Sealed confirmation set (NOT measured until after §9.3 freeze — firewall)

| symbol | checkpoint | predicted label (§0) | S_text | status |
|---|---|---|---|---|
| π0 | `lerobot/pi0_base` | **forget (partial)** | sealed | run at §9.5 |
| π0.5 | `lerobot/pi05_base` | **retain** (two-branch) | sealed | run at §9.5 |

Provenance: resolution at commit `1badf855` (vlat/reasoning-trajectory) · 2026-06-07.
