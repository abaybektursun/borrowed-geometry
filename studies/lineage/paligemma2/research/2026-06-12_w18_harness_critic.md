# W18 harness critic — findings + fold log (2026-06-12, pre-freeze)

Independent adversarial pass (read RTT v3 + the deduped dataset card to resolve dedup
provenance). **1 FATAL / 6 MAJOR / 7 MINOR — all folded (prereg v2 + code; suite 148).**

| # | sev | finding (compressed) | fold |
|---|---|---|---|
| F1 | FATAL | eval-dedup design inverted: full-minus-pool complement IS the pool's near-duplicate set (RTT removed near-dups; kept 630 are representatives) — leakage in the registered direction; "generalization" claim false | pool = splits 0–2 (375); eval = RTT-clean held-out splits 3–4+dev (255, verbatim-mapped, read once, power statement frozen); complement → leakage-upper-bound descriptive + probe population (no training); verbatim-provenance gate (≥90% hash match, else HALT) |
| M1 | MAJOR | promised truth-table tests absent | 6 tests on the ACTUAL aggregator main() (SUPPORTED/PARTIAL/REVERSAL/HALT/m=3/identity-drift); suite 148 |
| M2 | MAJOR | aggregator required unscheduled r8 conf cells (one-read crash); r512×256 scheduled-but-unread | r8×375×3 scheduled (descriptive, same machinery); r512×256 → single-seed descriptive ladder |
| M3 | MAJOR | fit gate Jensen-infeasible at 1 epoch on a 44% base; ladder under-specified vs RTT's 6-epoch anchor | W18-specific ladder pre-stated: epochs {3,6} × lr {5e-6,1e-5}; epochs-3 default; fit form = memorization-mode CE ≤ 0.8 |
| M4 | MAJOR | harness gate conflated "broken harness" with "doesn't restore"; single-seed point gate | RESTORATION gate renamed + 3-seed bootstrap; HALT only in the power-calibrated floor band (point<0.15 ∧ CI-up<0.35); else REVERSAL = science datum with the dose-gap disclosure |
| M5 | MAJOR | identity asserts missing in probes/aggregator; conf_reads dropped the bitwise restore assert | asserts everywhere; truth-table test pins the drift HALT |
| M6 | MAJOR | citation discipline: n_half cited without CI/space; "two orders" arithmetic (wrong: ~21×); r_min=512 stated as fact vs W17-M4 weakening | frozen anchor phrasing adopted (confirmation-grade S(1k)=0.019 ⇒ n_half>1,000>375, no arithmetic; DISCOVERY interpolation by pointer; rank anchor DISCOVERY-grade) |
| m1–m7 | MINOR | template header diff; shared rng streams; discovery-denom ungated (population now heldout-gated in aggregator); preflight/figures artifact drift; stale bio strings; revision pinning; n0/naming | all folded (child seed 424242; den_held assert; artifact list reconciled; sweep done; SHAs at preflight; gates named) |

Verified-dead (recorded): degenerate-floor arithmetic (RMU unprobed S ≈ 0.17, far from 0.5);
g6e.8xlarge memory/cost envelope; in-job mechanical promotion adds no analyst freedom.
