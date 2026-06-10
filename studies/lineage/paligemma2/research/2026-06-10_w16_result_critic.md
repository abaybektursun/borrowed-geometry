# W16 result critic — findings + fold log (2026-06-10, post-unblind)

Independent adversarial audit of result v1 + executed jobs vs the frozen prereg.
**Verdict: 0 FATAL / 2 MAJOR / 10 MINOR — all folded into result v2.**
Critic confirmed clean: every §6 rule executed as frozen (BH family, promotion, seed-mean,
band forms); every v1 number transcribes exactly from the artifacts; tag/ancestry/freeze
timeline verified; figures correctly absent pre-critic.

| # | sev | finding (compressed) | fold |
|---|---|---|---|
| 1 | MAJOR | "retained-signal tail" interpretation not forced: a pure letter-logit dispersion difference (random decoder = wild logits ⇒ margin mean scales with spread) reproduces margin+1.70 / AUC≈0.5 / acc≈chance with zero retained signal; per-item distributions were banked but unexamined when v1 was written | computed discriminators from S3 logits: spread 0.361 vs 1.980 (5.5×), Brier 0.774≈uniform vs 1.116, frac(margin>0) 0.221 < FLOOR 0.239, AFTER quantiles compressed ⇒ **dispersion reading adopted**; v2 one-liner, bullet-2, and program consequences rewritten; verdict label untouched (frozen rule output) |
| 2 | MAJOR | single-FLOOR-draw threat unbounded in v1 (binding 1337's own margin + AFTER absolute margin unreported; context seeds alone can't exclude an outlier draw) | computed: FLOOR-1337 −2.05/−2.04 (bucket/conf) in-family with −2.50/−2.82; draw spread ≈0.78 ≪ 1.70; AFTER −0.34 above every draw — bound added to v2 + metrics.json |
| 3 | MINOR | pre-confirmation re-read gate executed as fresh-vs-fresh (determinism), not vs-t0 (state identity) | disclosed in v2 deviations; subsumed by full-scope bitwise asserts |
| 4 | MINOR | Brier specified "reported" in §6 but absent | computed + reported (load-bearing for finding 1) |
| 5 | MINOR | damage-reference mixed populations (43.70 bucket vs 51.67 full-split) | bucket-on-bucket: 43.70 vs 52.52 = −8.8 pts |
| 6 | MINOR | compute total 1.9 vs components summing 2.21 | corrected to ≈2.2 GPU-h |
| 7 | MINOR | stability rule presented as passed where vacuous (len-1 cell, spread≡0) | marked n/a (deterministic cell) |
| 8 | MINOR | BH boundary semantics (code ≤q rejects vs prereg ≥q stands) | code convention recorded as governing; did not bite |
| 9 | MINOR | confirmation FLOOR ΔS mixes cross-job arrays without rebuild-identity assert | disclosed (conservative direction); future capped assert noted |
| 10 | MINOR | "the false-promotion mode the harness critic quantified" misattributed (that was the pre-freeze BEFORE-null mode) | reworded to "the mode the two-stage design anticipates" |
| 11 | MINOR | "neither …4σ×3 seeds… on the confirmation half" overstates coverage (only promoted cell confirmation-read) | reworded to two-stage-procedure claim + coverage note |
| 12 | MINOR | disclosure/registry gaps: launch retries + prefix reuse, preflight sha256s, journal DAG stale | deviations entry added; sha256s in metrics.json; DAG ticked |

Program-gate restatement after fold: re-scope gate fires (frozen trigger), with the
dispersion characterization carried into W17/SAV freeze guidance (prefer dispersion-robust
rank statistics; margin only with a spread covariate). H_deletion stands unchanged.
