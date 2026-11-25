# W16 harness critic — findings + fold log (2026-06-09, pre-freeze)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Adversarial critic pass on prereg v1 + the W16 code surfaces (independent agent; read
program spec, prereg, w16_probes, tests, text_eval diff, preflight job, reused surfaces).
**Verdict: 1 FATAL / 5 MAJOR / 7 MINOR — all folded into prereg v2 before freeze.**

| # | sev | finding (compressed) | fold |
|---|---|---|---|
| 1 | FATAL | BEFORE-side band is an invalid null: BEFORE is capability-intact, so aggressive cells (int4, σ=3e-2) have *negative* ΔS bands that AFTER-at-chance noise exceeds with p≈1 → auto-confirms H_suppression from noise; screening max-band similarly anti-conservative (15–50% spurious promotion est.) | null side = **FLOOR grid** (14 cells at controls + cell-matched confirmation null at unblind); BEFORE demoted to 6-cell descriptive damage reference. Prereg §2/§3/§5/§6 rewritten |
| 2 | MAJOR | Arm-A band (discovery-FLOOR bootstrap) misses AFTER sampling variance, cross-half mis-centering, FLOOR draw variance → ~30% false metric-induced family rate | replaced with paired per-item AFTER−FLOOR diff test on confirmation half (`arm_a_paired_diff`); FLOOR seed-context row added (§5); single-draw limitation in §8 |
| 3 | MAJOR | band-membership sentences vs BH-FDR paragraph could contradict; two-sided p undefined; equivalence claim unearned | governing procedure = BH at q=0.05 over tests run; p forms defined (+1-smoothed, percentile-inversion two-sided / exceedance one-sided); Arm-A "stands" labeled bounded-difference read |
| 4 | MAJOR | bootstrap under-specified: shared index vs independent; den≤0 handling; seed aggregation symmetry; common-random-numbers noise pairing unstated | `_boot_draws` engine: ONE shared index per draw, den≤0 dropped+counted (≥50% survival HALT); `cell_null_band` mirrors seed-mean; CRN disclosed §3 |
| 5 | MAJOR | verdict-bearing band/verdict code did not exist at critic time; would be written post-review unreviewed | decision arithmetic implemented as pure functions in `w16_probes` + planted-array tests (den≤0 case, shared-index pairing proof, null/signal Arm-A, BH truth table) — 30/30 green pre-freeze; jobs are thin wrappers |
| 6 | MAJOR | spec §4 positive control ("base-side probes must NOT shift capability") silently replaced; unsatisfiable as written but deviation undisclosed | §5 explicit deviation note: FLOOR cells are the structural null (cannot shift by construction); BEFORE damage reported descriptively |
| 7 | MINOR | unblind per-cycle assert was single reference tensor | full-scope bitwise + embed/norm spot-checks + pre-confirmation capped re-read (§5 row) |
| 8 | MINOR | masking-vs-filtered construction convention unstated | §2 masking convention paragraph |
| 9 | MINOR | 1-D norm-resident suppression unreachable by grid, claim overbroad | claim scoped to matrix-resident (§1) + §8 row |
| 10 | MINOR | W14's primary was blank-image; W16 audits text-only regime only | regime-scope paragraph (§1) + §8 row |
| 11 | MINOR | "band width" in stability rule undefined (one-sided band) | width ≡ p95−p50 of verdict null draws; spread ≡ max−min of 3 seed ΔS (§7) |
| 12 | MINOR | "bands instantiated at controls" contradicted by promoted-cell confirmation band data arriving at unblind | §6 note: form/percentile frozen, data collected mechanically at unblind, control-side only |
| 13 | MINOR | "base-side"/"BEFORE-side" terminology ambiguous vs spec's "base decoder" | §2 terminology block: null≡FLOOR, damage reference≡BEFORE, base = preflight-only; spec-instantiation rationale recorded |

Full critic text in the session transcript; this table is the canonical fold record.
Post-fold state: prereg v2, `w16_probes` decision arithmetic + 30 weight-free tests green.
