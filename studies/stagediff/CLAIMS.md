# STAGEDIFF claims ledger

One line per load-bearing claim. Status ∈ {PLANNED, MEASURED, VOID, RETRACTED}. Prose cites the ID.
A claim contradicted by its own artifact is retagged the day it is found.

| id | claim | readout | artifact | status |
|---|---|---|---|---|
| S-1 | Hop H5 (C4→C5) loses plain-text capability beyond the floor | B1-beh, B2 (confirmation) | | PLANNED |
| S-2 | Hop H4 (C3→C4) does not lose beyond the floor | B1-beh, B2 | | PLANNED |
| S-3 | At the primary hop, L_int < ½·L_beh (suppression, H1) | B1-int, k=10, band | | PLANNED |
| S-4 | Head + norm transplant recovers R_head ≥ 0.25 above control | I1 | | PLANNED |
| S-5 | Trace projection recovers R_trace above R_rand (deeper than a bias term) | I2 | | PLANNED |
| S-6 | A readable robot-domain trace exists at H5 (relevance − null ≥ 0.20) | TRACE | | PLANNED |
| S-7 | Lens vectors in band rotate less than the head drifts (parent-head reading) | ROT | | PLANNED |
| S-8 | J-lens hallucination rate is higher on the child than the parent | I3 | | PLANNED |
| S-9 | H5′ (DROID) reproduces the signs of S-3..S-5 | all | | PLANNED |
| S-10 | The fitting harness reproduces the released Qwen3-4B lens | preflight 9.1 | | PLANNED |

## Citation checks (a citation enters a document only after this line exists)

| paper | claim cited for | where read | quote location | predicted-by / consistent-with |
|---|---|---|---|---|
| Gurnee et al. (J-lens) | definition of J_ℓ; pass@k protocol; band L38–L92; swap procedure | Methods, §9.3 quantitative comparisons, App. pseudocode | read | — |
| Minder et al. 2510.13900 | ADL construction; overfitting account; App. E.2 VLM traces weaker | §3, §5, §4.2 | read | — |
| Fang et al. 2605.02881 (MolmoAct2) | recipe per stage; C5 tunes head + norm; insulation on/off | §2.2, §4.2.2, §4.3.1 | read | — |
| 2608.08904 (depth probes) | floor and cliff on Molmo2-ER → MolmoAct2-LIBERO | abstract only | TO READ before citing | — |
| 2311.12786, 2505.16831, 2501.13453 | suppression not deletion | TO READ for the specific claim | | |
| 2607.14280 | decodable but not steerable | TO READ before W3 | | |
