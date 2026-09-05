# STAGEDIFF claims ledger

One line per load-bearing claim. Status ∈ {PLANNED, MEASURED, VOID, RETRACTED}. Prose cites the ID.
A claim contradicted by its own artifact is retagged the day it is found.

| id | claim | readout | artifact | status |
|---|---|---|---|---|
| S-1 | Hop H5 (C4→C5) loses plain-text capability beyond the floor | B1-beh, B2 (confirmation) | `results/verdict/verdict.json` hops.H5: ΔB1 -0.096 [-0.192, -0.014], p_hop 0.041, BH not rejected; H5′ (C4→C6) ΔB1 -0.123, p_hop 0.012, BH rejected | MEASURED: H5 not by the frozen rule; H5′ LOSES (primary) |
| S-2 | Hop H4 (C3→C4) does not lose beyond the floor | B1-beh, B2 | hops.H4: ΔB1 -0.068 [-0.137, +0.000], p_hop 0.057 | MEASURED (holds) |
| S-3 | At the primary hop, L_int < ½·L_beh (suppression, H1) | B1-int, k=10, band | hops.H5p.L: J-lens VOID (fit-C4, fit-C6); logit lens L_int 0.036 [-0.116, 0.183] vs ½·L_beh 0.205 | VOID on the J-lens; MEASURED (holds) on the logit lens (secondary) |
| S-4 | Head + norm transplant recovers R_head ≥ 0.25 above control | I1 | pairs.H5p.B1-beh.I1: R +0.56 [+0.00, +1.60], control +0.11; H5: ΔW = 0 → R = 0 | MEASURED (does not carry by the rule) |
| S-5 | Trace projection recovers R_trace above R_rand (deeper than a bias term) | I2 | pairs.H5p.B1-beh.I2: R -1.11 [-5.67, -0.26], R_rand mean -0.12 | MEASURED (refuted: projection deepens the loss) |
| S-6 | A readable robot-domain trace exists at H5 (relevance − null ≥ 0.20) | TRACE | pairs.H5.TRACE and H5p.TRACE: relevance 0.00, null 0.00; read-out is elision/format tokens | MEASURED (refuted) |
| S-7 | Lens vectors in band rotate less than the head drifts (parent-head reading) | ROT | pairs.H5p.ROT band median 0.938 (parent head) = 0.934 (own heads); H5 0.923 | MEASURED (holds: ≥ 0.9, head choice irrelevant) |
| S-8 | J-lens hallucination rate is higher on the child than the parent | I3 | pairs.H5p.I3: child 0.69 (n 13) vs parent 0.875 (n 8); H5 child 1.00 (n 6) | MEASURED (not supported; n single digits) |
| S-9 | H5′ (DROID) reproduces the signs of S-3..S-5 | all | verdict grid row 'H5′ replication' | MEASURED (consistent on the adjudicated readouts; head differs) |
| S-10 | The fitting harness reproduces the released Qwen3-4B lens | preflight 9.1 | `results/stagediff/w0/preflight/3/out/metrics.json` gate: cos median(8..34) 0.962, top-1 agreement(18..34) 0.715 on 300 held-out positions, ours above identity at 18..30; 64 prompts, 32 s/prompt | MEASURED (PASS) |

## Citation checks (a citation enters a document only after this line exists)

| paper | claim cited for | where read | quote location | predicted-by / consistent-with |
|---|---|---|---|---|
| Gurnee et al. (J-lens) | definition of J_ℓ; pass@k protocol; band L38–L92; swap procedure | Methods, §9.3 quantitative comparisons, App. pseudocode | read | — |
| Minder et al. 2510.13900 | ADL construction; overfitting account; App. E.2 VLM traces weaker | §3, §5, §4.2 | read | — |
| Fang et al. 2605.02881 (MolmoAct2) | recipe per stage; C5 tunes head + norm; insulation on/off | §2.2, §4.2.2, §4.3.1 | read | — |
| 2608.08904 (depth probes) | floor and cliff on Molmo2-ER → MolmoAct2-LIBERO | abstract only | TO READ before citing | — |
| 2311.12786, 2505.16831, 2501.13453 | suppression not deletion | TO READ for the specific claim | | |
| 2607.14280 | decodable but not steerable | TO READ before W3 | | |
| 2601.18699 | text-only forgetting localized to early attention / mid-deep FFN (adjacent, not a head/trace/workspace split) | CK-9 abstract | TO READ before citing | — |
| 2605.20296 (Spectral Unforgetting) | post-hoc repair by SVD-filtering the weight delta (closest "cheap repair" competitor) | CK-9 abstract | TO READ before citing | — |
| 2605.30117 (VLA-Trace), 2603.19233 | VLA representation drift / feature sensitivity, no capability-loss attribution | CK-9 abstract | TO READ before citing | — |
| 2412.03467, 2509.22195 (VLM2VLA) | remedies for language degradation after multimodal / VLA tuning, no mechanism | CK-9 abstract | TO READ before citing | — |
| LessWrong "Reading into VLM hallucinations using the Jacobian lens" (2026-07-10) | prior J-lens on a VLM (LLaVA-1.5-7B), frozen, no VLA | CK-9 | TO READ before citing | — |
