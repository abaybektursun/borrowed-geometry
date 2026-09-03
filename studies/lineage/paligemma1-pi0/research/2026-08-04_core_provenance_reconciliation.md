# CORE-PROVENANCE — reconciliation note (2026-08-04, director)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Status: the addendum's question is ANSWERED — `H_inherited` — by a composition of two
independent executions.** This note exists because the addendum was executed twice, in two
worktrees, and the repo must not carry contradictory records for one question.

| leg | authoritative execution | verdict |
|---|---|---|
| **C6c** correspondence gate | **this worktree** (TESSERA-FIX): 36/36, overlap 0.9109 vs null 0.0325 | PASSES — "same subspace" is well-posed across the install hop |
| **C6a** install-write-in-core | both executions, independently | **CENSUS-ONLY** — the mandated base-matrix control vetoed the band (34/36 of PG1's own matrices also below it; the lineage's fifth unfailable null). No avoidance claim for the install write. |
| **C6b** base-LM load-bearing | **ERLANGEN fold** (worktree `../ntm-frozen-gemma-erlangen`, journal + result 2026-08-04; artifacts on S3): BOS-corrected instrument, PG1 positive control VALID (50.9×, base ppl 22.222 vs anchor ≈22.4), gemma-2b ablation **+4.509 ppl vs +0.086 matched-random (52.6×)** | **the core is load-bearing in `gemma-2b`** |
| joint | — | **H_inherited** (on the C6b causal leg alone; C6a contributes nothing, stated plainly) |

**This worktree's C6b attempt is VOID-INSTRUMENT-SUPERSEDED, not merely VOID:** no BOS (base ppl
51.8 — the same pathology ERLANGEN measured at 45.8 pre-fix, with the same
random-ablation-improves signature) and the PG1 positive-control arm never wired. Its honest
self-VOID was correct; the valid execution elsewhere resolves the question. Note for the record:
the "repo records ~13.7" comparison in the VOID diagnosis conflates objects — 13.7 is
`gemma-2b`'s own text ppl (VLAT), 22.4 is PG1's blank-image anchor.

**Registry rule:** ONE CORE-PROVENANCE row, verdict `H_inherited`, pointing at the ERLANGEN C6b
artifacts + this worktree's C6c artifact; this worktree's C6b marked superseded in that row's
provenance, never listed as an open leg.

**Governance addition (the fork rule, clause 3):** the fork-prevention rule (one blessed copy,
sha-compare at freeze) did not prevent *duplicate execution*. New clause: **one question, one
execution owner** — when a spec/addendum is dispatched, its registry/MAP row gains a `claimed-by`
marker (worktree + date); a second executor encountering the claim verifies-and-cross-references
instead of re-running. Adopted as standing MAP governance alongside clauses 1–2.
