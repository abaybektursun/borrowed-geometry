# STAGEDIFF claims ledger

One line per load-bearing claim. Status ∈ {PLANNED, MEASURED, VOID, RETRACTED}. Prose cites the ID.
A claim contradicted by its own artifact is retagged the day it is found.

| id | claim | readout | artifact | status |
|---|---|---|---|---|
| S-1 | Hop H5 (C4→C5) loses plain-text capability beyond the floor | B1-beh, B2 (confirmation) | `results/verdict/verdict.json` hops.H5 ΔB1 -0.096 [-0.192, -0.014], hops.H5p ΔB1 -0.123 [-0.219, -0.027]; `verdicts.H0_status`; `phenomenon_robustness`; `review.convention` | UNDECIDED (2026-09-05): the frozen rule fired at H5′ only, but the rule had no room (floor 0.117 > τ 0.05) and is seed-fragile (20 000 draws and the exact test reject no hop); the sign of the loss at H5 and H5′ is robust to three start tokens, its size (0.07–0.15) and the hop ordering are not |
| S-2 | Hop H4 (C3→C4) does not lose beyond the floor | B1-beh, B2 | hops.H4: ΔB1 -0.068 [-0.137, +0.000], p_hop 0.057 | MEASURED (holds under the frozen rule; the rule has no room below 0.12, so "does not lose" means "not detectable at n 73") |
| S-3 | At the primary hop, L_int < ½·L_beh (suppression, H1) | B1-int, k=10, band | hops.H5p.L: J-lens VOID (fit-C4, fit-C6); logit lens L_int 0.036 [-0.116, 0.183] vs ½·L_beh 0.205; `review.lens_sizes` (fit converged at 16 prompts; J-lens 0.3–0.6× the logit lens on C3–C6) | VOID on the J-lens (instrument, not fit size); MEASURED (holds) on the logit lens (secondary) |
| S-4 | Head + norm transplant recovers R_head ≥ 0.25 above control | I1 | pairs.H5p.B1-beh: counts_of_n parent 22, child 13, I1 18, I1rand 14 of 73; R +0.56 [+0.00, +1.60] SE 0.48; carry_gate_room.head could_pass false (2·SE 0.96 > 0.89); H5: ΔW = 0 → R = 0 | UNDECIDED (2026-09-05): the carry clause could not have passed; point estimate at the predicted value, interval 0 to 1.6 |
| S-5 | Trace projection recovers R_trace above R_rand (deeper than a bias term) | I2 | pairs.H5p.B1-beh.I2: R -1.11 [-5.67, -0.26] (3/73); `review.probe_i2` (cos(δ̄, μ_C) 0.75; μ_C projection → 0.014); banks: δ̄ removes 0.94 of the activation energy vs 0.0005 random (`results/REVIEW_2026-09-05.md` P3) | VOID as a trace test (2026-09-05): the control is not energy-matched by three orders of magnitude; the projection is a norm ablation. Re-decided by E3 (S-13) |
| S-6 | A readable robot-domain trace exists at H5 (relevance − null ≥ 0.20) | TRACE | pairs.H5.TRACE and H5p.TRACE: relevance 0.00 at every cell, null 0.00 in every draw (flags); prefix-only readout, 2 955 added rows unseen | VOID (2026-09-05): the readout had no power and no reach; E3 adds μ_P and full-vocabulary relevance |
| S-7 | Lens vectors in band rotate less than the head drifts (parent-head reading) | ROT | pairs.H5p.ROT band median 0.938 (parent head) = 0.934 (own heads); H5 0.923; `pairs.*.ROT.floor` | UNFLOORED until E2 lands (no identity-pair value existed); then MEASURED or VOID by `floor.measurable` |
| S-8 | J-lens hallucination rate is higher on the child than the parent | I3 | pairs.H5p.I3: child live 0.31 (n 13) vs parent 0.125 (n 8); flip_to_alt_max 0.08; `I3.naming` | RENAMED (2026-09-05): the instrument ablates the old read-out direction (flip-to-alternative ≤ 0.08), so these are ablation flip rates; n single digits; decides nothing |
| S-9 | H5′ (DROID) reproduces the signs of S-3..S-5 | all | verdict grid row 'H5′ replication'; `review.convention.hop_deltas` (C5 vs C6 never differ under any start token) | MEASURED: both robot hops show the same sign of loss under every start token and the same UNDECIDED attribution; they differ on the head (ΔW 0 vs 1.6 %) |
| S-10 | The fitting harness reproduces the released Qwen3-4B lens | preflight 9.1 | `results/stagediff/w0/preflight/3/out/metrics.json` gate: cos median(8..34) 0.962, top-1 agreement(18..34) 0.715 on 300 held-out positions, ours above identity at 18..30; 64 prompts, 32 s/prompt | MEASURED (PASS) |
| S-11 | The B1-beh loss and its per-hop attribution depend on the start token | B1-beh under none / `<\|im_end\|>` / `<\|endoftext\|>` | `results/w5/probe-{C0,C4,C5,C6}/1`; `review.convention`: C6 0.301 / 0.178 / 0.247; H5′ Δ −0.068 / −0.123 / −0.151; C0→C4 −0.137 / −0.219 / −0.041 | MEASURED (2026-09-05, exploratory): sign at H5/H5′ robust, size and ordering not; E1 completes C1–C3 |
| S-12 | The J-lens's deficit against the logit lens on C3–C6 is the instrument, not fit size | B1-int pass@10 under 16 / 32 / 64-prompt fits | `results/w5/probe-*/1` readouts.lens_sizes; `review.lens_sizes` | MEASURED (2026-09-05, exploratory): converged at 16 prompts; ratio 0.83–1.0 on C0–C2, 0.3–0.6 on C3–C6 |
| S-13 | Anything in δ̄ survives an energy-matched control (δ̄ ⊥ μ_C costs more than random; δ̄ costs more than matched directions) | I2 energy-matched (E3) | `results/w6/i2m-{H5,H5p}/…`; `review.i2_matched` | PLANNED (E3; expectation in JOURNAL before launch) |
| S-14 | The robot-hop loss is a loss of the answer, not a flattening of the output distribution (candidate-rank Δ ≈ strict Δ) | E1 candidate rank + entropy, three start tokens | `results/w6/rank-C*/…`; `review.quantity` | PLANNED (E1; expectation in JOURNAL before launch) |

## Citation checks (a citation enters a document only after this line exists)

| paper | claim cited for | where read | quote location | predicted-by / consistent-with |
|---|---|---|---|---|
| Gurnee et al. (J-lens) | definition of J_ℓ; pass@k protocol; band L38–L92; swap procedure | Methods, §9.3 quantitative comparisons, App. pseudocode | read | — |
| Minder et al. 2510.13900 | ADL construction; overfitting account; App. E.2 VLM traces weaker | §3, §5, §4.2 | read | — |
| Fang et al. 2605.02881 (MolmoAct2) | recipe per stage; C5 tunes head + norm; insulation on/off | §2.2, §4.2.2, §4.3.1 | read | — |
| 2608.08904 (depth probes) | floor and cliff on Molmo2-ER → MolmoAct2-LIBERO | abstract only | TO READ before citing | — |
| 2311.12786, 2505.16831, 2501.13453 | suppression not deletion | TO READ (plan D8) — the logit-lens H1 reading rhymes with them; check before unifying | | |
| 2506.00688 (SEFE) | superficial vs essential forgetting: MMLU-flat while argmax/perplexity degrade is the published pattern | TO READ (plan D8): the write-up must position against it or the result reads as a relabel | | |
| 2607.14280 (DiMaS) | decodable but not steerable — bears on I3 (F9) | TO READ (plan D8, before the write-up is final; flagged by the director: was due before W3 and skipped) | | |
| 2601.18699 | text-only forgetting localized to early attention / mid-deep FFN (adjacent, not a head/trace/workspace split) | CK-9 abstract | TO READ before citing | — |
| 2605.20296 (Spectral Unforgetting) | post-hoc repair by SVD-filtering the weight delta (closest "cheap repair" competitor) | CK-9 abstract | TO READ before citing | — |
| 2605.30117 (VLA-Trace), 2603.19233 | VLA representation drift / feature sensitivity, no capability-loss attribution | CK-9 abstract | TO READ before citing | — |
| 2412.03467, 2509.22195 (VLM2VLA) | remedies for language degradation after multimodal / VLA tuning, no mechanism | CK-9 abstract | TO READ before citing | — |
| LessWrong "Reading into VLM hallucinations using the Jacobian lens" (2026-07-10) | prior J-lens on a VLM (LLaVA-1.5-7B), frozen, no VLA | CK-9 | TO READ before citing | — |
