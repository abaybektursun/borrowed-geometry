# RELEARN — claims record

One line per load-bearing claim. Status `PLANNED` means the claim's slot exists and no number has been produced; `CUT`
means the claim's arm was removed before the freeze (SPEC §0.1 D15) and the ID is not reused. At the unblind each
planned line gets its value, its artifact key and one of the tags `CONFIRMATORY` (a frozen step of SPEC §6.3 on F),
`DISCOVERY` (D, or frozen before the unblind), `EXPLORATORY` (any other number, or a dated deviation) or
`DOES-NOT-COUNT` (a gate removed it). After a SPEC §6.4 stop, every line without a value gets status `STOPPED (<gate>)`
and lines with values keep their tags. If G-SEAL fails, C1 is `DOES-NOT-COUNT` (`DNC (G-SEAL)`), C2–C5 are `EXPLORATORY`,
and C1–C5 carry `SEAL-BROKEN`. A claim its artifact contradicts is retagged the day it is found. Prose in
`RESULT.md` cites claims by ID. Artifact keys below are planned paths in `results/<run>/verdict.json` (written by
`scripts/relearn_analyze.py --phase unblind`) unless another file is named.

| id | status | planned tag | claim (template) | planned artifact key |
|---|---|---|---|---|
| C1 | PLANNED | CONFIRMATORY | The frozen step-1 rule returns `<RECOVERABLE \| RECOVERED-WITHOUT-WORD-ORDER \| NOT-RECOVERABLE-AT-16M \| INDETERMINATE \| DNC (<gates>) \| STOPPED (<gate>)>` for ROBOT-HOP at 16M on F, with notes `<SEED-SIGN \| RECIPE-UNVERIFIED \| ROOM-NARROW \| LR-MISMATCH \| SEAL-BROKEN \| none>`. | `steps.step1.label`, `steps.step1.notes` |
| C2 | PLANNED | CONFIRMATORY | S(ROBOT-HOP, 16M, F, 3 seeds pooled) = `<x>` [`<lo>`, `<hi>`] (95 %); gain over SHUFFLE = `<g>` points [`<lo>`, `<hi>`]; per-seed gains `<g1, g2, g3>`. | `steps.step1.S`, `steps.step1.gain`, `steps.step1.per_seed` |
| C3 | PLANNED | CONFIRMATORY | At 16M on F, MMLU cloze accuracy is ROBOT-HOP `<a>` %, SHUFFLE `<b>` %, FLOOR `<c>` %, PARENT `<d>` %. | `steps.step1.acc` |
| C4 | PLANNED | CONFIRMATORY | The frozen step-2 rule returns `<READOUT \| LAST-LAYERS \| BODY \| MIXED \| DNC \| STOPPED (<gate>)>`, with notes `<LR-BIAS \| SEAL-BROKEN \| none>`; ρ_affine = `<r1>` [97.5 % CI], ρ_last3 = `<r2>` [97.5 % CI]; beside it, the AFFINE and LAST3 gains on VLM-HOP at 1M (X7). | `steps.step2.*` |
| C5 | PLANNED | CONFIRMATORY | The frozen step-3 rule returns `<VLM-HOP-HIGHER-S-AT-4M \| ROBOT-HOP-HIGHER-S-AT-4M \| UNRESOLVED \| EXPLORATORY \| STOPPED (<gate>)>`, with note `<SEAL-BROKEN \| none>`; Δ at 4M on F = `<d>` [97.5 % CI]. | `steps.step3.*` |
| C6 | PLANNED | DISCOVERY | G-PRE: (a) swap-back letter accuracies on D reproduce VLAT within 1.0 point with ≥ 97 % per-item agreement; (b) ERLANGEN-protocol perplexities within 2 %; (c) budget-0 cloze on D for PARENT, FLOOR, ROBOT-HOP agrees with PCR's per-item banks on ≥ 97 % of items, accuracy within 0.5 point (values listed; any arm REFERENCE-MISMATCH named). | `results/j1a_bank/metrics.json → gates.G-PRE` (PARENT, FLOOR), `results/j1b_budget0/metrics.json → gates.G-PRE` (VLM-HOP, ROBOT-HOP) |
| C7 | PLANNED | DISCOVERY | G-PIN and G-BANK: every weight file's and dataset's revision and sha256 are recorded; gemma-2b and PaliGemma tokenizers give identical ids on every scored string; π0's and PG1's head rows align with PG1's and gemma-2b's (median cosine margin over rows offset by one ≥ 0.5). | `results/j1a_bank/metrics.json → gates.G-PIN`, `results/j1a_bank/pins.json` |
| C8 | PLANNED | DISCOVERY | Budget-0 MMLU cloze accuracy on D: PARENT, FLOOR, VLM-HOP, ROBOT-HOP (the first own-embed cloze number for PG1 from a primary artifact; π0's reproduces PCR's). | `results/j1a_bank/metrics.json → budget0.R1.D` (PARENT, FLOOR), `results/j1b_budget0/metrics.json → budget0.R1.D` (VLM-HOP, ROBOT-HOP) |
| C9 | PLANNED | DISCOVERY | G-RANGE value: acc_PARENT(R1, D, 0) − 0.25 = `<x>`. | `thresholds.json → gates.G-RANGE` |
| C10 | PLANNED | DISCOVERY | The lr picks on G are FULL (VLM-HOP) r_V = `<lr>`, AFFINE `<lr>`, LAST3 `<lr>`, FULL (ROBOT-HOP, J3b) r_B = `<lr>`; acc_G(r_B) − acc_G(r_V) on ROBOT-HOP = `<d>` [95 % CI]; ROBOT-HOP and SHUFFLE trained at `<lr>`; LR-MISMATCH `<yes \| no>`; G-RECIPE on D∖G: S₀,D(VLM-HOP, 0) = `<s0>`, S(VLM-HOP, 1M) = `<x>`, gain over budget 0 = `<g>` [CI], or NOT-COUNTED. | `thresholds.json → lr`, `gates.G-RECIPE` |
| C11 | PLANNED | DISCOVERY | Room check: hw_S of S_D(VLM-HOP, 1M), scaled to F, = `<h>`; θ_low used = `<θ>` (0.30 unless re-chosen, with the dated note; one choice per data version, both journaled); ROOM-NARROW `<yes \| no>`. | `thresholds.json → room`, `theta_low` |
| C12 | PLANNED | DISCOVERY | G-IDENTITY: wrappers at init differ from the unwrapped model by at most `<e>` nats; PARENT at 16M minus budget 0 on D = `<d>` points (fails only below −max(2·hw, 0.02)). | `discovery.json → gates.G-IDENTITY` |
| C13 | PLANNED | DISCOVERY | G-FLOOR: FLOOR at 16M on D reads `<a>` % (rule [20 %, acc_D(FLOOR, 0) + 2 half-widths]). | `discovery.json → gates.G-FLOOR` |
| C14 | PLANNED | DISCOVERY | Data: each rung delivered `<n>` realized tokens (≥ 0.98 × N); the 8-token filter dropped `<k>` of `<m>` windows; token-array sha256 per rung, equal in every job. | `results/<run>/data_manifest.json` |
| C15 | PLANNED | DISCOVERY | The D ladder (acc and S at 0/1M/4M/16M) for every starred arm, as in figure F1. | `discovery.json → ladder` |
| C16 | PLANNED | EXPLORATORY | n_half per arm and n_half(ROBOT-HOP)/n_half(VLM-HOP) = `<x>` (censoring stated). | `verdict.json → exploratory.n_half` |
| C17 | PLANNED | EXPLORATORY | R2 letter accuracy (both surfaces) against R1 cloze accuracy per arm and checkpoint: whether letter moves less than cloze under general text (Dominguez-Olmedo et al.). | `verdict.json → exploratory.R2` |
| C18 | PLANNED | EXPLORATORY | R3 wikitext-103 test perplexity per arm at budget 0 and 16M (fit check, not capability). | `verdict.json → exploratory.R3` |
| C19 | CUT | — | ROBOT-HOP-2 (π0.5) ladder; cut in v1.1, the first successor (SPEC §3). | — |
| C20 | CUT | — | VLM-HOP-AFFINE ladder at 4M and 16M; cut in v1.1; its 1M runs are the AFFINE lr search (C10). | — |
| C21 | PLANNED | EXPLORATORY | R1 summed-log-prob decision against the per-token-mean decision (systematic term). | `verdict.json → exploratory.r1_variant` |
| C22 | PLANNED | DISCOVERY | G-SEAL: the latest thresholds sha256 was committed in `JOURNAL.md` before the unblind, no F aggregate appears in any job log or `metrics.json`, and no F file but `sealed/samples/` was on the laptop before it. | `verdict.json → gates.G-SEAL` |
| C23 | PLANNED | DISCOVERY | Predictions: one label, point value and probability per confirmatory row 1a–3c were committed in `JOURNAL.md` before the unblind (commit SHA). | `JOURNAL.md`, `verdict.json → predictions_commit` |
