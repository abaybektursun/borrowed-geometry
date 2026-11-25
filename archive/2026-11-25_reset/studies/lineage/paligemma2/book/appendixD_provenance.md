# Appendix D — Provenance

> *Every number used in the book, mapped to its workstream and its source of truth. This mirrors the
> conceptual note's provenance section (`research/2026-05-31_conceptual_lessons.md` §7). The book never
> asserts a number on its own authority — it points here, and here points to the committed computation.*
>
> **Rule (Ch 21, R4):** numbers are *recomputed from source*, never transcribed from prose. The "source
> of truth" column is where the number actually lives; the chapter cites it, it does not own it.

---

## Headline numbers

| Quantity (as used in book) | Chapter | Workstream | Source of truth |
|---|---|---|---|
| Free-standing text-QA ~25% vs base ~53% (MMLU at chance) | Ch 0, Ch 12 | **W11-A** | conceptual note §7; committed metrics (best-checkpoint) |
| Capability loss isolated to decoder weights (swap-back) | Ch 12 | **W11-A** | W11-A swap-back result; committed metrics |
| Vision preservation `S_A ≈ 0.93` | Ch 11 | **A1** | conceptual note §7; committed metrics |
| Language preservation `S_B ≈ 0.16` | Ch 11 | **A1** | conceptual note §7; committed metrics |
| Connector = diffuse re-basis of pre-existing SigLIP structure | Ch 11 | **W11-B** | W11-B result; committed metrics |
| Emergent feature fraction ≈ 0 (no new features) | Ch 13 | **W4**, **W9** | conceptual note §7 (W9 sealed-half diff-SAE) |
| `ΔW` uniform **full-rank** (eff-rank ~1440, all layers) | Ch 13 | **W1** | conceptual note §7; committed metrics |
| Depth-ordered routing circuit | (Ch 15 context) | **W5** | conceptual note §7 |
| Graft closes **58% of KL gap**, installs **0% RefCOCO** | Ch 0, Ch 14 | **GraftLM** | conceptual note §7; committed metrics |
| Capability needs ~eff-rank edit **inside ΔW change-subspace**; random/low-rank fail | Ch 14 | **GraftLM** | conceptual note §7 (subspace necessity) |

## W12 (the discovery — Ch 15)

All from **W12**, frozen pre-registration `w12-gain-routing-prereg` @ `0f4d81b` (base→pt language model,
182 decoder matrices, matched-random null; **DISCOVERY, n = 1**). Source of truth: conceptual note §7 /
§3.6 and the frozen prereg commit.

| Quantity | Value (as used) |
|---|---|
| Exact-gain enrichment over matched-random null | **18×** (single most anomalous component) |
| Exact-gain absolute energy | **~0.5%** (negligible by magnitude) |
| Routing (off-diagonal) share of in-span energy | **≈50%** (only ~1.37× its null — big, barely enriched) |
| Routing carries text-forgetting | routing-only recon **R_cap 0.98** vs gain-only **0.30** |
| Out-of-span causally necessary for vision install | in-span recon **0/300** RefCOCO vs **0.33** full |
| Necessity ≠ privilege | random `ΔW` of equal norm also has an out-of-span part |
| Verdict | **MIXED, gain-enrichment-dominated**; *enrichment ≠ energy ≠ function* |

## Second witness (Ch 19) — cross-domain, archival

| Quantity | Source / status |
|---|---|
| Success-independent decode ~0.94 (CCA-style) | borrowed-geometry archive; **cross-domain, pattern not numbers** |
| "Importance transfers, function does not" | borrowed-geometry archive (B.6) |

> **Caveat (Ch 19 buried body):** the second-witness figures come from the earlier borrowed-geometry line,
> which predates some current metric conventions. They corroborate the *pattern* (holds survives, done
> does not; decodable floats free of used), **not** the Part III magnitudes. Do not compare digit-to-digit.

## Claim-strength tags (Ch 21, R5)

| Claim | Tag |
|---|---|
| No new features / full-rank follows from `ΔW = δxᵀ` | **predicted-by** (our math, Ch 16) |
| Green dashboard: encoded ≠ used, capability gone, swap-localized | **ours** (existence proof, n=1) |
| Triple dissociation (enrichment ≠ energy ≠ function) | **ours** (discovery, n=1) |
| Fault-width metric; width ≈ routing | **ours, untested** (definition + conjecture) |
| Rotation/re-basis signature agreeing with prior FT-geometry work | **consistent-with** |
| Second witness (toy-domain split) | **consistent-with**, cross-domain |
| "Retrieval-geometry" as a term | **ours** (shorthand, *not* a literature term — Ch 18) |

> **Discipline note.** Pre-PR#20 reports use final-step metrics; post-PR#20 use best-checkpoint. The book
> uses post-boundary (best-checkpoint) numbers only; legacy final-step numbers are **not** quoted. Any
> baseline comparison regenerates baselines from the canonical script and records the commit SHA before
> comparing. (This is the project's standing rule; it is the reason several earlier reports were retracted.)
