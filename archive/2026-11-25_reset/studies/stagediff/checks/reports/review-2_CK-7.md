CHECKER: CK-7 Numbers versus artifacts   WAVE: review-2 (2026-09-05, final render after w6)   VERDICT: FLAG
EVIDENCE: results/RESULTS.md:96 — "E3b (controls matched to δ̄ ⊥ μ_C's energy inside the top-3 PC span)" twice; artifact `results/w6/i2mb-H5/2/out/metrics.json:args.n_pcs` = 8 and `results/w6/i2mb-H5p/3/out/metrics.json:args.n_pcs` = 8
EVIDENCE: results/RESULTS.md:96 — same sentence prints "(top-8-PC span)" from `review.i2_matched.H5.clauses.e3b_note`, so the render self-contradicts within one clause
EVIDENCE: CLAIMS.md:21 (S-14) — "2.9 → 5.7 nats as run" vs `review.quantity.H5p.im_end.child_entropy` = 5.647040678648388 (→ 5.6)
EVIDENCE: results/EXECUTIVE_SUMMARY.md:28 — "2.9 → 5.6 as run" is correct for the same key, so S-14 disagrees with the summary and with RESULTS.md:35 ("2.91 → 5.65")
EVIDENCE: results/EXECUTIVE_SUMMARY.md lines 1–39 (above "Randomly drawn samples") = 599 words — within the ≤ 600 limit
FLAG DETAIL: Two prose numbers do not resolve to their artifacts — the E3b control span is printed as "top-3 PC" in both hop clauses when both landed E3b cells ran with n_pcs = 8, and CLAIMS S-14 prints the DROID as-run entropy as 5.7 when the both-halves artifact value is 5.647 (5.6); every other number in scope matches to the printed precision.
FIX: Re-render RESULTS.md line 96 with the span read from `args.n_pcs` (a stale literal "3" survives from the pre-widening E3b run) and correct S-14's "5.7" to "5.6".
(Every other number in scope — 60-odd values across RESULTS "What survives"/E1/R3/R4/refutation table/positioning, EXECUTIVE_SUMMARY, S-3/S-7/S-13/S-14 — resolved to its key; list kept in the checker transcript.)
