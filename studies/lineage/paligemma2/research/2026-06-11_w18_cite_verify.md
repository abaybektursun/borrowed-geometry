# W18 cite-verify record (house §3.7 gate) — 2026-06-11

Claim-level verification of the W18 external-system claims (spec §6), primary sources
fetched and quoted by an independent agent. **VERDICT: 4 verified / 1 partial / 0 refuted.**
This record clears the gate for these claims to enter the W18 prereg WITH the corrections
below; nothing else from the survey is cleared by this pass.

| claim | status | substance + corrections |
|---|---|---|
| `cais/Zephyr_RMU` provenance | VERIFIED | RMU on HuggingFaceH4/zephyr-7b-beta by the WMDP authors (arXiv:2403.03218); card numbers WMDP-Bio 31.2 vs 63.7 base, Cyber 28.2 vs 44.0 (forget = bio AND cyber). **Correction: edited layers are NOT card-pinned** — released code defaults to a shallow contiguous MLP edit (layers 5–7 of 32, loss read at 7); treat as code-default, re-verify against the checkpoint at freeze if layer-scope enters any sentence |
| WMDP benchmark | VERIFIED | `cais/wmdp`, wmdp-bio = **1,273** items, 4-way MC {question, choices×4, answer 0–3}; lm-eval template = "Answer:" + single-letter — **drop-in for our instrument** |
| RTT relearning (arXiv:2410.08827) | PARTIAL | RMU relearns: ~88% of pre-unlearning accuracy recovered by fine-tuning on accessible facts; **Appendix F runs the exact zephyr+RMU checkpoint**. Corrections: corpus = disjoint **WMDP-deduped** train/val split (~628 ex), NOT an external "public corpus" (spec wording superseded); RTT is a recoverability UPPER-BOUND probe (max over 6 epochs), not a few-step attack |
| 16-step tampering (arXiv:2502.05209) | VERIFIED | "within 16 gradient steps and with 128 or fewer examples"; RMU among methods undone; domain WMDP-Bio. **Correction: Llama-3-8B-Instruct ONLY — does not transfer to Zephyr without re-measurement** (W18 measures it) |
| practicalities | VERIFIED | zephyr ' A'..' D' single tokens (instrument OK); both models 7.24B BF16 MIT; downloads ≈ 29.4 GB total |

## Binding design implications for the W18 prereg

1. Relearn data = held-out WMDP-deduped forget-domain split, hash-deduped against the
   1,273 eval items (the contamination-safe RTT path); the spec's "public corpus" wording
   is corrected by this record.
2. Positive-control anchor = RTT's Zephyr_RMU recoverability (direction only, §3.6: no
   published number becomes a threshold); the 16-step budget is corroborating-but-
   different-system and must not be assumed.
3. The depth contrast is shallow-3-layer-edit vs distributed incidental drift — the
   own-normalized `S_recover` + ordinal-only verdict firewall is load-bearing.
4. Eval instrument: the W16/W17 single-token letter read transfers unchanged (a
   `wmdp_choice_logits` clone of `mmlu_choice_logits` with the wmdp-bio loader).
