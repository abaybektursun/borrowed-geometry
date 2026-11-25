# W17 harness critic — findings + fold log (2026-06-10, pre-freeze)

Independent adversarial pass on prereg v1 + executed code. **3 FATAL / 7 MAJOR / 10 MINOR —
all folded into prereg v2 + code before the tag.** Full critic text in session transcript;
this table is the canonical record.

| # | sev | finding (compressed) | fold |
|---|---|---|---|
| F1 | FATAL | fp32 adapters on bf16 models ⇒ CUDA dtype crash in every GPU cell; offline gate was fp32-only (false assurance); naive bf16 cast would underflow AdamW | dtype-safe forward (fp32 A/B masters, delta cast to x.dtype); bf16 TinyDec regression test; in-flight preflight KILLED pre-crash (i-04d8942b86ccf4355) and relaunched post-fix |
| F2 | FATAL | BH family ill-defined (4 named, ≥6 actual; AUC "joining" ambiguous; 1k floor reference unconstructible; n* aggregation + H_format supported-branch unstated) | §6 rewritten: PRIMARY m=5 enumerated tests; AUC = separate m=3 secondary family; shuffled@1k decision cell ADDED (7 cells, spec deviation disclosed); any-of-across-n*/both-conjuncts-within-n*; H_format = equivalence read of test 4 |
| F3 | FATAL | bands unconstructible as drafted (sources/statistic/percentile/CI-semantics undefined; cross-half transfer = W16 MAJOR-2 hole; seed-only null omits item variance of a between-decoder contrast) | superiority bands ELIMINATED — paired shared-index item bootstrap of seed-mean per-item difference arrays IS the test (computed mechanically at unblind); only δ_eq remains (sources named, form frozen, transfer disclosed, supported-equivalence branches downgraded to qualified) |
| M1 | MAJOR | single random-decoder draw = whole no-prior ladder, undisclosed | threat row + decoder-seed 1338/1339 DISCOVERY context cells |
| M2 | MAJOR | α/r ≠ eq1's convention (composite scale 2.0); rank axis = effective-LR confound; r∈{8,64} never recipe-validated | α=2r pinned (composite 2.0 at every rank); ledger corrected; per-rank fit checks at controls |
| M3 | MAJOR | retain pool (200k lines ≈ 11–14M tok) < 16k-cell budget (~19–24M; RACE-dominated prompts) ⇒ mid-stage HALT | pool → 600k lines; preflight gate computes realized 16k budget vs pool tokens |
| M4 | MAJOR | 0-shot train vs 5-shot eval gap undisclosed; biases absolute S_recover/n_half | threat row + estimand qualifier |
| M5 | MAJOR | "token/step-matched" overstates (loss-tokens ~500× apart) | matching semantics stated; loss_tokens recorded; conservative direction noted |
| M6 | MAJOR | controls/unblind jobs + §6 truth-table test listed as done but nonexistent; freeze criterion unsatisfiable | execution order rewritten: jobs + truth-table + schema tests + wiring smoke BEFORE tag |
| M7 | MAJOR | cross-arch (H100/L40S) kernel drift would silently mix bands/arrays; 0.999 slack could mask it | all science runs g6e-pinned (overrides H100-first for verdict-bearing runs, disclosed); gpu recorded per cell; fallback arch ⇒ re-run gate 1 |
| m1–m10 | MINOR | n=0 cells uncounted; allclose rtol hidden; loss-decreasing gate missing; full-FT silently dropped; ppl dropped; shuffle-seed coupling undocumented; recipe band FORMS unstated; §12 inputs wrong (≈30–45 realistic); build-both overhead; r=512 fit smoke missing | all folded: n=0 = 2 counted cells + equality assert; array_equal semantics; first→last epoch gate; full-FT drop disclosed; ppl descriptive at decision cells; shuffle-seed sentence; fit/stability forms frozen; §12 rebuilt (26–39); manifest batching noted; preflight gate 2b r=512 |

Post-fold state: prereg v2; code fixes committed @ b73ab9a; suite 121/121.
Remaining pre-tag: `w17_controls.py` + `w17_unblind.py` + §6 truth-table test + wiring smoke.
