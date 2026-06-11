# W17 result critic — findings + fold log (2026-06-10, post-unblind)

Independent adversarial audit; the critic REPRODUCED the full verdict path bit-exact from
raw S3 artifacts (BH recomputation, per-seed S, spreads, AUCs, manifests, timeline, frozen
code identity) before issuing findings. **0 FATAL / 5 MAJOR / 9 MINOR — all folded into
result v2 + `infra/pg/w17_metrics_finalize.py`. Verdicts unchanged.**

| # | sev | finding (compressed) | fold |
|---|---|---|---|
| M1 | MAJOR | n=0 "exact" gate silently downgraded to acc-banking; critic RAN it: per-item match 0.9806, 24.05 vs 24.32 — frozen "B=0 ⇒ exact" premise mis-specified (filtered-vs-masked numerics), wiring confirmed | executed comparison folded into metrics + doc; gate relabeled APPROXIMATE |
| M2 | MAJOR | recipe-conditionality: recipe selected on BEFORE (sibling of treatment) under a criterion vacuous for the random arm; random@16k train CE never crosses ln4 (1.70–1.72) — "conservative uniformly across arms" was wrong | scope sentence added to verdict block (relearning-cost superiority at matched budget, NOT random-trainability bound); threat row; amendment claim corrected |
| M3 | MAJOR | n_half lacked the prereg-promised CI; interpolation space unfrozen (lin 10.4k vs log 8.4k); single-seed sensitivity | item-bootstrap CIs computed from banked arrays, BOTH spaces reported, sensitivities stated |
| M4 | MAJOR | per-rank fit check (frozen §5 row) never executed; r≤64 never exits the chance-CE training floor — capacity vs under-optimization unresolved | rank claim weakened ("only r=512 exits the training floor"); CE values reported; GraftLM bridge marked suggestive |
| M5 | MAJOR | sav-floor@1k "+0.017 real edge" overclaimed: seed-1339-driven, 11× below δ_eq(1k); item bootstrap doesn't propagate seed-sampling variance | "real" dropped; fragility + statistic-conditioning stated |
| m6 | MINOR | amendment dating/labeling wrong in v1 header | re-dated (bf16+window256 pre-freeze; micro-batch+fit-form post-freeze); "control-side evidenced, trainer-wide applied" |
| m7 | MINOR | metrics augmentation unscripted | `w17_metrics_finalize.py` committed, re-runnable |
| m8 | MINOR | journal gaps; "δ_eq draws banked" false | journal correction entry; δ_eq re-derivable only by re-training band sources — disclosed |
| m9 | MINOR | δ_eq code = p95 of pooled MAX (wider than prose) | construction disclosed; direction weakens only the instability guard; no spread approached δ |
| m10 | MINOR | compute understated (a2 ≈ 4.5 GPU-h) | total corrected to ≈ 24.5 GPU-h |
| m11 | MINOR | figures absent without status note | deferral noted (house desync rule); suite generated with v2 |
| m12 | MINOR | AUC secondary single-seed unlabeled in doc | binding-seed qualifier added |
| m13 | MINOR | stability control ran α=2r vs frozen α=r | disclosed (stronger perturbation — conservative) |
| m14 | MINOR | range-claim nits (r64 span, 0.0581) | tightened |

Program-gate restatement after fold: H_savings supported with the M2 scope sentence
attached; W18 ∥ SAV-A unblock stands; the rank-gate feeds W18 as DISCOVERY context only.
