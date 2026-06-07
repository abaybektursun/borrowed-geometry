# BASELINES_XGEN — recomputed Gemma-1 comparators (prereg §9.0)

> **SCAFFOLD — not yet populated.** Numbers are filled from the frozen artifacts at §9.4/§9.5.
> Do NOT quote any cell marked `<run>` until populated. **Firewall:** never transport a PG2
> *number* into a PG1 threshold — PG1 thresholds are set on PG1 control data only; PG2 enters
> as verdict LABELS only. **Anchor discipline:** the `published` MMLU value baked into
> `text_eval.mmlu_accuracy` is **51.3 = Gemma-2** — do NOT reuse it here.

Base SHA at scaffold time: `b9d0366`. Freeze SHA (set at §9.3): `<freeze>`.

## Entities (verified — `infra/pg/entities.py`)
| role | repo_id | revision | note |
|---|---|---|---|
| base Gemma-1 | `google/gemma-2b` (`ENTITIES["L0_g1"]`) | pin at §9.0 (`--base-revision`) | `model_type == "gemma"` (NOT gemma2) |
| PaliGemma-1 | `google/paligemma-3b-pt-224` (`ENTITIES["PG1"]`) | main | LM tower = Gemma-1; E0a init-family PASS |

## V2 dimension-counting null (analytic — no GPU; `gain_routing.null_band`)
The matched-random null for f_perp depends only on matrix shape: `f_perp_null = 1 − r²/(m·n)`,
`r = min(m, n)`. Resolved per the base gemma-2b MLP weight shapes at §9.4 (`base_cfg`), NOT
hardcoded here. For the standard gemma-2b geometry (hidden 2048, intermediate 16384) every MLP
matrix has `r = 2048` and `m·n = 2048·16384`, so `f_perp_null = 1 − 2048/16384 = 0.875` for all
of `gate_proj`/`up_proj`/`down_proj` — **CONFIRM the shapes from `base_cfg` in `carrier.json` at
§9.4**, do not quote 0.875 until confirmed. Square attention matrices: `f_perp ≡ 0` (excluded).

| MLP matrix shape | r | analytic f_perp_null | null p95 (3 seeds) |
|---|---|---|---|
| `gate_proj` `<from base_cfg>` | `<r>` | `<run: carrier.json>` | `<run>` |
| `up_proj`   `<from base_cfg>` | `<r>` | `<run>` | `<run>` |
| `down_proj` `<from base_cfg>` | `<r>` | `<run>` | `<run>` |

## V1 behavioral comparators (GPU — `xgen_deletion`, §9.5)
MMLU 5-shot single-token-answer, `text_eval.mmlu_accuracy`, swap-back shell (text path).
| arm | MMLU acc % | source |
|---|---|---|
| positive control — standalone base gemma-2b | `<run: deletion.json mmlu.base>` | harness validity |
| BEFORE — swap-back(base decoder) | `<run: mmlu.BEFORE>` | S_text denominator |
| FLOOR — swap-back(random decoder) | `<run: mmlu.FLOOR>` | S_text 0-anchor |
| power gate headroom (base − floor), acc | `<run>` | `Δ_min = 0.10` (else read on perplexity) |

`θ_forget` = FLOOR + eval-noise band, frozen on the **discovery half** at §9.5 (not here).

## Published anchor — CITE-VERIFIED at §9.0 (do NOT use Gemma-2's 51.3)
The Gemma-1 (`gemma-2b`) published MMLU 5-shot number, passed to `xgen_deletion --published-mmlu`
for the §9.2/§9.5 positive-control tol (3.0pp).
- **value: 42.3** (MMLU 5-shot, gemma-2b / Gemma-1 2B)
- **source: Gemma Technical Report, arXiv:2403.08295** (academic-benchmarks table; the 2B column,
  MMLU 5-shot row). Verified via web search 2026-06-07 against the primary report — **NOT** the
  Gemma-2 value 51.3 baked into `text_eval.mmlu_accuracy['published']`.
- the swap-back positive control reproduces this within tol; `xgen_deletion --published-mmlu 42.3`.

## Provenance
Every `<run>` cell: `{run_id, s3_path, commit}` recorded alongside in `results/xgen/metrics.json`.
Regenerated, never transcribed. See `memory/feedback_baseline_discipline.md`.
