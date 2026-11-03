# RELEARN — claims record

One line per load-bearing claim. Status `PLANNED` means the claim's slot exists and no number has been produced. At
the unblind each line gets its value, its artifact key and one of the tags `CONFIRMATORY` (a frozen step of SPEC §6.3
on F), `DISCOVERY` (D, or frozen before the unblind), `EXPLORATORY` (any other number, or a dated deviation) or
`DOES-NOT-COUNT` (a gate removed it). A claim its artifact contradicts is retagged the day it is found. Prose in
`RESULT.md` cites claims by ID. Artifact keys below are planned paths in `results/<run>/verdict.json` (written by
`scripts/relearn_analyze.py --phase unblind`) unless another file is named.

| id | status | planned tag | claim (template) | planned artifact key |
|---|---|---|---|---|
| C1 | PLANNED | CONFIRMATORY | The frozen step-1 rule returns `<RECOVERABLE \| NOT-RECOVERABLE-AT-16M \| INDETERMINATE \| DNC>` for ROBOT-HOP at 16M on F. | `steps.step1.label`, `steps.step1.notes` |
| C2 | PLANNED | CONFIRMATORY | S(ROBOT-HOP, 16M, F, 3 seeds pooled) = `<x>` [`<lo>`, `<hi>`]; gain over SHUFFLE = `<g>` points [`<lo>`, `<hi>`]; per-seed gains `<g1, g2, g3>`. | `steps.step1.S`, `steps.step1.gain`, `steps.step1.per_seed` |
| C3 | PLANNED | CONFIRMATORY | At 16M on F, MMLU cloze accuracy is ROBOT-HOP `<a>` %, SHUFFLE `<b>` %, FLOOR `<c>` %, PARENT `<d>` %. | `steps.step1.acc` |
| C4 | PLANNED | CONFIRMATORY | The frozen step-2 rule returns `<READOUT \| LAST-LAYERS \| BODY \| MIXED \| DNC>`; ρ_affine = `<r1>` [CI], ρ_last3 = `<r2>` [CI]; share of draws with S(ROBOT-HOP) ≤ 0 = `<f>`. | `steps.step2.*` |
| C5 | PLANNED | CONFIRMATORY | The frozen step-3 rule returns `<ROBOT-HOP-DEEPER \| SHALLOWER \| UNRESOLVED \| EXPLORATORY>`; Δ at 4M on F = `<d>` [CI]. | `steps.step3.*` |
| C6 | PLANNED | DISCOVERY | G-PRE: the swap-back letter accuracies and the ERLANGEN-protocol perplexities reproduce within tolerance (values listed). | `results/<preflight>/metrics.json → gates.G-PRE` |
| C7 | PLANNED | DISCOVERY | G-PIN and G-BANK: every weight file's revision and sha256 are recorded; gemma-2b and PaliGemma tokenizers give identical ids on every scored string. | `results/<preflight>/metrics.json → gates.G-PIN`, `pins.json` |
| C8 | PLANNED | DISCOVERY | Budget-0 MMLU cloze accuracy on D: PARENT, FLOOR, VLM-HOP, ROBOT-HOP, ROBOT-HOP-2 (first own-embed cloze numbers for PG1 and π0 from a primary artifact). | `results/<preflight>/metrics.json → budget0.R1.D` |
| C9 | PLANNED | DISCOVERY | G-RANGE value: acc_PARENT(R1, D, 0) − 0.25 = `<x>`. | `thresholds.json → gates.G-RANGE` |
| C10 | PLANNED | DISCOVERY | The lr picks are FULL `<lr>` and AFFINE `<lr>`; G-RECIPE: S_D(VLM-HOP, 1M) = `<x>`, gain over budget 0 = `<g>` [CI]. | `thresholds.json → lr`, `gates.G-RECIPE` |
| C11 | PLANNED | DISCOVERY | Room check: S₀(FLOOR@1M), S₀(PARENT@1M) and half-widths; θ_low used = `<θ>` (0.30 unless re-chosen, with the dated note). | `thresholds.json → room`, `theta_low` |
| C12 | PLANNED | DISCOVERY | G-IDENTITY: wrappers at init differ from the unwrapped model by at most `<e>` nats; PARENT at 16M differs from budget 0 by `<d>` points on D. | `discovery.json → gates.G-IDENTITY` |
| C13 | PLANNED | DISCOVERY | G-FLOOR: FLOOR at 16M on D reads `<a>` % (rule [20 %, 25 % + 2 half-widths]). | `discovery.json → gates.G-FLOOR` |
| C14 | PLANNED | DISCOVERY | Data: each rung delivered `<n>` realized tokens (≥ 0.98 × N); the 8-token filter dropped `<k>` of `<m>` windows; token-array sha256 per rung. | `results/<run>/data_manifest.json` |
| C15 | PLANNED | DISCOVERY | The D ladder (acc and S at 0/1M/4M/16M) for every arm, as in figure F1. | `discovery.json → ladder` |
| C16 | PLANNED | EXPLORATORY | n_half per arm and n_half(ROBOT-HOP)/n_half(VLM-HOP) = `<x>` (censoring stated). | `verdict.json → exploratory.n_half` |
| C17 | PLANNED | EXPLORATORY | R2 letter accuracy (both surfaces) against R1 cloze accuracy per arm: the letter/content split on this lineage. | `verdict.json → exploratory.R2` |
| C18 | PLANNED | EXPLORATORY | R3 wikitext-103 test perplexity per arm and rung (fit check, not capability). | `verdict.json → exploratory.R3` |
| C19 | PLANNED | EXPLORATORY | ROBOT-HOP-2 (π0.5) ladder on D and budget 0 on F. | `verdict.json → exploratory.robot_hop_2` |
| C20 | PLANNED | EXPLORATORY | VLM-HOP-AFFINE ladder on D and its ρ against VLM-HOP. | `verdict.json → exploratory.vlm_hop_affine` |
| C21 | PLANNED | EXPLORATORY | R1 summed-log-prob decision against the per-token-mean decision (systematic term). | `verdict.json → exploratory.r1_variant` |
| C22 | PLANNED | DISCOVERY | G-SEAL: the thresholds sha256 was committed in `JOURNAL.md` before the unblind, and no F aggregate appears in any job log. | `verdict.json → gates.G-SEAL` |
