# NEURONOFF — journal

One entry per milestone: date, what changed, why, what is open. Never backfilled. Predictions precede every
confirmation read (SPEC §9.3); `unblind` refuses unless the PREDICTIONS heading below was committed before the
thresholds file.

## 2026-10-25T18:16:59Z — offline gate (SPEC §9.2 F1–F3)

- Worktree `/Users/abaybektursun/projects/interp_research-neuronoff`, branch `neurons/off`, after merging
  `neurons/off-code` b744a6a3 (merge commit 175f6c49). Local Python: the scratchpad venv `nvenv` (torch 2.11.0,
  transformers 5.9.0, pytest 9.0.3, tokenizers 0.22.2); no model weights on the laptop.
- F1 tests: `python -m pytest tests/test_neuron_off_core.py -q` → `64 passed, 2 warnings in 157.53s (0:02:37)`.
- F1 dry runs: `python -m infra.aws_pg.jobs.neuron_off_dryrun --arch <qwen3|gemma3|olmo3> --out /private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/0f2ef942-cd26-4a8c-a7cd-c0151d51650a/scratchpad/neuronoff/dry/<arch>`; each
  `job/metrics.json` reads `status: complete`, known_number_pass, determinism_pass, identity_failing_input_fails all
  true, G-floor 2 of 2 layers pass, 153 Arm A poles and one Arm B pole done; the analysis steps print
  ARMB_COUNTS_OK and a STUDY row.
- F1 tokenizer check (`python -m infra.pg.neuron_off_analysis tokcheck`): Q4B (tokenizer.json sha be75606093db) 79 of
  80 records keep the prefix property, L04N5165+ prompt 7 fails, as SPEC §5.3 expected; G4 (daab2354f8a7) 60 of 60.
- F2: `make_plan.py` reproduced every committed plan, pairs and budget file byte for byte at 5bda0edb; no plan file
  changed since.
- F3: merge clean (disjoint files); `.pgvenv` linked (excluded from git); `git status --short` empty.
- Open: the preflight (SPEC §9.4 L1) and everything after it. Nothing launched.

## 2026-10-25T18:16:59Z — PREDICTIONS

Written before any GPU run of this study; copied verbatim from SPEC §5.6 and the predicted column of SPEC §11.

### 5.6 Pre-registered predictions (written 2026-10-25, before any GPU run)

| pole | R1 verdict | Δ_pole R1 (nats) | behaviour changed | where the loss sits |
|---|---|---|---|---|
| G4 L06N599+ (import as) | SPECIAL | 0.05–1.0 | no | on the alias token after " as" (R3 > R2) |
| Q4B L11N5238+ (FOREIGN KEY) | SPECIAL | 0.05–1.0 | no | on the token after " KEY" |
| G4 L08N7823+ (REFERENCES) | SPECIAL | 0.05–1.0 | no | on the table name after REFERENCES |
| Q4B L08N3398- (title attribute) | SPECIAL | 0.05–1.0 | no | on `="` after " title" |
| G4 L07N10202- (useEffect) | NOT-SPECIAL | < 0.1 | no | most continuations do not contain "(()" |
| Q4B L27N2924- (Angular) | NOT-SPECIAL | < 0.1 | no | the pole fires after "Angular", mostly past the scored span |
| Q4B L04N5165+ (TeX, layer 4) | NOT-SPECIAL | < 0.1 | no | — |

Summary predictions: SPECIAL for at least 3 of 7 poles, probability 0.6; behaviour changed for at least 1 of 7,
probability 0.2; where SPECIAL, no substitute construct dominates (the model still writes the construct; the loss is a
spread of probability, not a switch). A prediction that lands elsewhere is reported as missed.

Prediction grid (SPEC §11, predicted column):

| readout | predicted (2026-10-25) | probability |
| --- | --- | --- |
| own-context, study label (amended A1 label set) | H_cause | 0.35 (POSITIVE, BELOW δ 0.2; H_morcos 0.25; H_readout or NEGATIVE, BELOW δ 0.1; MIXED 0.1) |
| own-context M, Q4B / G4 / O7 | > 0, absolute own_dnll on both sides below 0.05 nats median | — |
| collateral, study label | EQUIVALENT | 0.45 (H_spec or LESS, BELOW δ 0.25; REVERSED or MORE, BELOW δ 0.2; MIXED 0.1) |
| class-stable row (A3) same direction as the headline | yes | 0.7 |
| predictable-target row (A6) same direction as the headline | yes | 0.75 |
| energy-normalized direction agrees with raw (A5) | yes in every model | 0.75 |
| explainer strata same sign (B3) | yes | 0.7 |
| G-pc pass rate | ≥ 90% of poles per model | 0.7 |
| Arm B SPECIAL count | ≥ 3 of 7 (per pole: §5.6) | 0.6 |
| Arm B behaviour changed | 0 of 7 | 0.8 |

## 2026-10-25T18:21:49Z — preflight launched (SPEC §9.4 L1)

- Plans on S3 (`results/neurons/off/plans/1/plan_<M>.json`) checked against the committed files before launch:
  sha256 Q4B 7af5184d…, G4 b280de5c…, O7 cef5db7d…, all equal (F5 done at 18:17Z).
- Command: SPEC §9.4 L1 verbatim (`--max-poles 3 --max-arm-b 1`, `--budget-min 60`).
- Launch call 18:19:24Z, returned 18:21:49Z. Instance `i-0064aa1ae3fa09108`, type g6e.4xlarge (tried
  g6e.2xlarge first; the launcher fell through to the second listed type), prefix
  `results/neurons/off/pre_q4b/1`, reaper deadline 2026-10-25T19:31:47Z. Liveness record only.
