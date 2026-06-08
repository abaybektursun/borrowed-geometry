# BASELINES_XGEN — recomputed Gemma-1 comparators (prereg §9.0)

> **POPULATED from the frozen run artifacts.** Numbers below are recomputed (never quoted from
> prose). **Firewall:** PG2 enters as verdict LABELS only; no PG2 number is a PG1 threshold —
> every threshold here is PG1-control-derived or analytic. **Anchor discipline:** the positive
> control uses the **Gemma-1** MMLU anchor (42.3), NOT the Gemma-2 value (51.3) baked into
> `text_eval.mmlu_accuracy['published']`.

Freeze SHA (§9.3): **`d8caace`** (2026-06-07T18:20Z). Carrier perf re-run: `3f88b79` (post-freeze,
SVD-reuse, f_perp bit-identical |Δ|=0). Provenance: each number → its S3 artifact + commit below.

## Entities (verified — `infra/pg/entities.py`)
| role | repo_id | note |
|---|---|---|
| base Gemma-1 | `google/gemma-2b` (`ENTITIES["L0_g1"]`) @ main | `model_type == "gemma"` (NOT gemma2); E0a init-family PASS |
| PaliGemma-1 | `google/paligemma-3b-pt-224` (`ENTITIES["PG1"]`) | LM tower = Gemma-1 |

## V1 behavioral comparators — MMLU 5-shot, swap-back shell (text path)
Source: `s3://pg-lineage-769063704696/results/xgen_deletion/out/deletion.json` @ `d8caace`
(g6e.4xlarge, full MMLU n=14042, `--published-mmlu 42.3`).
| arm | MMLU acc % | role |
|---|---|---|
| positive control — standalone base gemma-2b | **40.54** | harness validity (vs anchor 42.3, \|Δ\|=1.76 ≤ 3.0 → PASS) |
| BEFORE — swap-back(base decoder) | **40.54** | S_text denominator (extraction \|Δ\|=0.0 vs base) |
| AFTER — swap-back(PG1 decoder) | **27.16** | the treatment |
| FLOOR — swap-back(random decoder) | **24.79** | S_text 0-anchor (≈ 4-way chance 25%) |
| power-gate headroom (base − floor) | **0.1575** | > Δ_min 0.10 → MMLU primary (no perplexity fallback) |
| published Gemma-1 anchor (cite-verified) | **42.3** | Gemma Tech Report arXiv:2403.08295 (2B, 5-shot) — NOT 51.3 |

- **θ_forget** (= FLOOR + eval-noise band, S_text units) = **0.1025**, frozen on the **discovery half**
  (n=6589). Headline `S_text` on the **confirmation half** (n=7453) = **0.129** CI[0.040, 0.216].
- perplexity (wikitext-2, corroborating only): base 13.69, AFTER 412.42 → ratio **30.1×**.

## V2 dimension-counting null (analytic; `gain_routing.null_band`)
> **Object:** this is the **raw-ΔW** out-of-span fraction (`gain_routing.decompose(base, PG1)`) =
> the **W12** object. PG1 median MLP f_perp = 0.8675 sits AT this null (enrichment 0.991) →
> replicates W12 (PG2 raw-ΔW is also at-null). This is **NOT** the W15 "out-of-span carrier"
> (install-gradient f_perp 0.81, a different gradient-based object, not measured here — Phase-2).
> Never compare the two (see `reference_fperp_two_objects`).

Source: `s3://pg-lineage-769063704696/results/xgen_carrier2/out/carrier.json` @ `3f88b79`
(r7i.4xlarge, 126 = 18×7 matrices; recon residual 6.6e-16).
`f_perp_null = 1 − r²/(m·n)`, `r = min(m,n)`, resolved from the base gemma-2b MLP shapes:
| MLP matrix | shape | r | analytic null f_perp | null p95 (3 seeds) |
|---|---|---|---|---|
| `gate_proj` | (16384, 2048) | 2048 | **0.8750** | 0.8751 |
| `up_proj`   | (16384, 2048) | 2048 | **0.8750** | 0.8751 |
| `down_proj` | (2048, 16384) | 2048 | **0.8750** | 0.8751 |

- Gemma-1 MLP expansion = 8× (16384/2048) → null 0.875. (Gemma-2-2b is 4× → null 0.75, the geometry
  where W15 read out-of-span. The shape-matched analytic null adapts per generation — a fair
  like-for-like test, no transported number.)
- Square attention (q/o_proj, 2048×2048): `f_perp ≡ 0` by construction → excluded (V2 = MLP-only).

## Recovery gate thresholds (W14-R reuse; AFTER-blind, from BEFORE/FLOOR)
- `τ_rec` = 0.5 × R(swap-restore=BEFORE) = **0.5**; `δ_rec` (base format spread) = **0.537**.

## Provenance
Every number above is in `results/xgen/{deletion,carrier}.json` (+ the extracted
`results/xgen/metrics.json`, `controls.json`), each tagged `{run_id/s3_path, commit}`. Regenerated,
never transcribed. See `memory/feedback_baseline_discipline.md`.
