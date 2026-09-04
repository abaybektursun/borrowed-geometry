# TESSERA critic pass — finding register

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **THIS IS NOT THE VERBATIM CRITIC REPORT.** The follow-up fix spec (§0) calls for the critic's text
> to be committed verbatim as this file, before any fold edit, so that every fold cites a stable
> finding number. **The verbatim report is not on disk in any worktree** — searched
> `ntm-frozen-gemma`, `-tessera`, `-parallax`, `-dashboards`, all git history since 2026-08-02, and
> `outputs/`. It was delivered in a session whose transcript this agent cannot read back.
>
> Reproducing it "verbatim" from memory would mean **fabricating another model's text and
> attributing it to that model.** That is not done here.
>
> **Amendment AF-1 (recorded before any fold edit).** This register reconstructs each finding from
> the fix spec's own §3 fold ledger and §1.2 hypothesis table — both authored by the user *from* the
> critic report, and both committed before any fold edit. Every row below cites the spec line it is
> reconstructed from. This preserves the function the verbatim file was to serve — **stable,
> citable finding numbers 1–17** — while being explicit that the wording is the spec's and the
> user's, not the critic's.
>
> If the verbatim report becomes available, it should replace this file and the fold should be
> re-checked against it. Nothing in the fold depends on wording beyond what §3 states.

## Disposition key

The critic classified 17 findings as **12 CONFIRMED-DEFECT** and **5 PLAUSIBLE** (fix spec §0). The
per-finding split is not recoverable from the spec, so this register does not guess it; each row is
folded on its merits and the fold is the same either way.

## The register

| # | finding (reconstructed from fix spec §3 / §1.2) | reconstructed from |
|---|---|---|
| 1 | Result 6's "real minority erasure term" is unadjudicated: N4 (reconstruction patch-back) was never run, so "erasure" vs "unmeasurable through this forward" is undecided. §4 and grid row 9 do not disclose that N4 was not run. | §3 row 1; §1.2 `H_pi0-forward-readable` |
| 2 | Result 5's headline overstates; the ft-min verdict cell disagrees with `fraction_verdict` recomputed from banked values; latent **counts** are not printed beside fractions. | §3 row 2 |
| 3 | The identity band is not a usable null. (a) it may be a decoder-symmetry artifact; Results 5/6 are verdicted against a zero-width band. | §3 row 3; §1.2 `H_band-artifact` |
| 4 | **N3 (permuted-label control) FIRED** in K1 — the permuted value +0.0337 is nearly the real +0.0410 — and the registered response to a fired N3 was "halt". The run continued; neither Result 7 nor grid row 9 says so. Result 8 does not state that its sign source is same-as-permuted. | §3 row 4 |
| 5 | Result 8's "~1 bit" overstates: with the outcome already public, the seal's information content is **≈0 bits**. The journal's reason #2 (the outcome was public) was dropped from the result doc. | §3 row 5 |
| 6 | Result 9's bare "n\* = 580" implies a precision the ±8% ladder does not support; the full 13-point ladder (incl. ranks 2/150/350, the rank-2 raw dip, retention > 1.0) is in the journal but not the doc. The rank-350 robust form should carry the claim. | §3 row 6 |
| 7 | Result 10 calls itself "pre-registered" without scoping that to Leg 1; the decisive-leg assembly (the shuffle-null leg) was chosen after seeing W4's setting; `NULL_FIRES_MIN = 0.01` has no stated provenance; registries were edited before the re-audit, violating the spec's ordering. | §3 row 7 |
| 8 | Result 3's D1 denominator is wrong: the "matched-random increase" is a **between-null** difference, not a same-base control. Both median-of-ratios (0.388) and ratio-of-medians (0.453) should be printed pending a re-based computation. | §3 row 8; §1.2 `H_avoidance-magnitude` |
| 9 | Result 11 mislabels two of its six reproductions (they are **shuffle**-emergent, not emergent); the replication count double-counts; "independent" is wrong where the cells overlap. | §3 row 9 |
| 10 | Banked `survival_fraction` is defined as `1 − emergent_fraction`, which is **not survival**; reported rows should use `1 − LOST`. The `tessera_crosscoder.py` docstring asserts the wrong semantics. | §3 row 10 |
| 11 | §7's F-K family declares m = 5 but only 2 of 5 members were produced; the accounting is not stated, and K2's row carries no family tag in the artifact. | §3 row 11 |
| 12 | The install pair's multimodal forward deviates from the other pairs (gemma-2b decoder in a PG1 shell) and this post-freeze deviation is not disclosed in Result 5. | §3 row 12 |
| 13 | A12's reference-null branch is **one-sided**: it can report ABOVE-FT-REFERENCE but has no symmetric BELOW branch, so a genuine "the lineage hops overlap LESS than unrelated FTs" signal is invisible. | §3 row 13; §1.2 `H_hops-disjoint-below-ft` |
| 14 | MAP.md's three TESSERA probe cells are not updated, and TESSERA has no rows in RESEARCH_INDEX or the README ledger — so the map is not consistent-and-complete as claimed. | §3 row 14 |
| 15 | P3's initial VOID and the scale-ladder amendment that resolved it are not in the result doc's §9; Result 9 omits that the plant's gain (0.139) is far below the real capability's (0.544). | §3 row 15 |
| 16 | Result 3 does not state `n_null`; the matched-rotation null uses a **shared seed** across matrices, which correlates the per-matrix nulls; C3 must use per-matrix seeds per `invariant_core`'s scheme. | §3 row 16 |
| 17 | Result 3's pre-registration ("≥30/36") was a low-risk prediction given the 24-unit result, and the doc does not say so. | §3 row 17 |

## Acceptance

Each row's fix and its mechanical acceptance check are in fix spec §3. The fold is complete when
`tessera_fix_check.py` passes every check or the finding is rebutted in writing with its reason.
