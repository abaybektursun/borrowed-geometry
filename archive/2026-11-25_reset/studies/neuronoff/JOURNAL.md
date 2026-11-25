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

## 2026-10-25T18:50Z — preflight result (SPEC §9.4 L2–L4)

Artifacts: `s3://pg-lineage-769063704696/results/neurons/off/pre_q4b/1/` synced to `bank/off/pre_q4b/1/` (L7);
`STATUS exit=0`; `out/metrics.json` `status: complete`, started 18:27:05Z, updated 18:35:00Z; instance
`i-0064aa1ae3fa09108` (g6e.4xlarge) shutting down at 18:35:58Z. Copies of `metrics.json`, `controls.json` and
`manifest.json` committed under `results/pre_q4b/1/`. Files opened (SPEC §9.3): `metrics.json`, `controls.json`,
`manifest.json`, the three `samples/*.jsonl`, `arm_b/L11N5238p_teacher.jsonl`, `arm_b/L11N5238p_samples.jsonl`, and
the gate and failing-input fields only of the three `poles/*.json` (L2 asks that every registered failing input
failed; those inputs live in the per-pole files). `pairs_Q4B.json` was not joined to any of them.

L2 gate readings (controls.json; bounds from SPEC §6):

| gate | reading | bound | registered failing input | result |
|---|---|---|---|---|
| G-known | 3.0893088575 against banked 3.0893311076, abs diff 2.23e-5 nats | ≤ 0.005 | layer-0 MLP zeroed: 4.9413, abs diff 1.852 | pass; failing input fails |
| G-det | clean repeat max abs dlogit 0.0 over 4,094 positions (windows 0, 1) | = 0 | token 100 of window 1 replaced: 21.04 | pass; failing input fails |
| G-ident failing input | a := 1.5·a at every neuron of layer 4 (pole L04N5557-): 10.06 | must be > 0 | — | fails as required |
| G-floor | 31 of 31 layers constructible (slices 64–2048), every max abs dlogit 0.0 | = 0 | (j, −σ): minimum over layers 0.25 | pass; every failing input fails |
| P6 deterministic mode | `deterministic_algorithms: true`, `CUBLAS_WORKSPACE_CONFIG :4096:8`; the job completed, no op raised | — | — | P6 not triggered |

`metrics.gates`: known_number_pass, determinism_pass, identity_failing_input_fails all true; floor n_pass 31 of 31,
n_not_constructible 0. Known number reproduced: |ours − banked| = 2.2e-5 nats.

Per-pole gates of the three preflight Arm A poles (L04N5557-, L04N5165-, L31N6653+): G-ident 0.0 for all three;
G-fit pass for all three (median rel err 0.0019–0.0041, p95 0.0072–0.0139, 0 sign mismatches); G-fit failing input
(neuron i+1) fails for all three (median rel err 0.998–1.002; sign mismatches 0, 0 and 66 of 100 — SPEC §6 expected
"near half"; the gate still fails on the median); G-pc failing input (identity, ΔNLL 0.0) fails for all three. G-pc
itself: pass for L04N5557- (0.247 nats) and L31N6653+ (0.496), fail for L04N5165- (−0.0053 < 0.05; its first held-out
context has clean p(target) 0.991). That is the registered pole-level branch (pole cancelled), not a model gate.

L3 sample check:
- Input. own_ablation: the token at `tok` is the held-out token and `text_before` ends right before it (L31N6653+
  rank 51: "… BEYOND" + " A" → target " RE"; L04N5557- rank 46: "… in acidic" + " pH" → " led"). Collateral sample
  positions lie in windows 0–15 (tok 15863, 3758, 14790). Arm B prompt 0 is the written prompt, 60 prompt tokens, and
  the continuation tokens spell the written continuation `' FOREIGN KEY (customer_id) REFERENCES customers(id)'`;
  prefix property 20 of 20.
- Output format: every SCHEMA §3.4–3.6 key present; 120 teacher lines (20 prompts × 6 conditions); 1,220 sample
  lines (3 × 400 + 20 identity on prompt 0).
- Scored quantity: the model's own next-token NLL of the true next token; `clean.nll = −ln p_target` with the target
  in the model's own top 5 at the same probability (e.g. 4.655 ↔ p 0.00951).
- Clean against identity on prompt 0: 20 of 20 completions token-identical; identity teacher max abs dlogit 0.0 on
  all 20 prompts. `pole_a_inputs` (clean line) is 5.16 at the input " KEY", the pole's label token.

Preflight verdict: pass (status complete, every model gate true, every registered failing input failed).

L4 throughput and the frozen budget rule:
- R = `progress.tokens_per_second` = 2291.0956 (1,078,557 tokens / 470.76 s).
- Projected Arm A hours = (44,569,571/R + 46,304,362/R + 56,546,074/(0.56·R))/3600 = 23.26; total = 23.26 + 0.4 +
  0.75 = 24.41 h > 11 h → drop O7.
- Recomputed without O7: (44,569,571 + 46,304,362)/R/3600 = 11.02 h before Arm B and fixed time (11.92 with 0.4 +
  0.5); still > 11 h → keep only the first 70 pairs of each remaining model.
- `--max-poles` by the SPEC's wording (index in `plan.order`, Arm A poles only, of the last of pair 70's poles and
  its null partner; `python3 -I -c` over `plan_<M>.json` and `pairs_<M>.json`):
  - Q4B: pair 70 = Q4B-A070 (L06N7740-, L06N5544+ at indices 155, 156); its control has no null partner →
    `--max-poles 156` of 212. Inside: 70 complete pairs, 24 complete null pairs.
  - G4: pair 70 = G4-A070 (L25N5115-, L25N6962+ at 159, 160); its control's null partner is control-control G4-N038
    with L25N7615- at index 202 → `--max-poles 202` of 217. Inside: 90 complete pairs, 35 complete null pairs. The
    literal index runs more than 70 pairs because the partner is another pair's control; the wording was followed
    and the analysis reads every measured pair (analysis rule B8 cancels pairs not measured).
- L5 budgets, ceil(60 × 1.3 × (tokens_M/R + ArmB_M + 0.25)) with tokens_M the forward tokens of the first
  `--max-poles` Arm A poles (formula re-derived from `make_plan.own_tokens`; it reproduces `budget.json` totals and
  the SPEC's 156 / 157 min at R = 8,000): Q4B 32,788,430 tokens → 346 min; G4 43,043,013 tokens → 439 min.
- Observation (not used by the rule): R is dominated by Arm B sampling (stage times: gates 51 s, Arm B 384 s, Arm A
  40 s). Arm-A-only throughput in the preflight = 531,383 tokens / 39.79 s = 13,355 tokens/s; at that rate the full
  three-cell plan projects to about 3.8 GPU-h. The frozen rule decides; O7 and the dropped pairs are not run.
- Correction (18:53Z) to the observation line above: at 13,355 tokens/s the three-cell Arm A projects to 3.99 h
  (L4 formula), 5.14 h with Arm B and fixed time, not "about 3.8 GPU-h". The rule's outcome is unchanged.

## 2026-10-25T18:43:04Z — main cells launched (SPEC §9.4 L5; O7 dropped by L4)

- Time correction: the two preceding headings carry hand-written times (18:50Z, 18:53Z) that were wrong; the
  commits are 7067ee7b at 18:40:20Z and 250e7b90 at 18:40:31Z (git), which is when those entries were written.
- Q4B: launch call 18:40:38Z, returned 18:41:54Z; instance `i-04cc88b41f0f87bc1` (g6e.2xlarge), prefix
  `results/neurons/off/q4b/1`, `--max-poles 156`, `--budget-min 346`, reaper deadline 2026-10-26T00:37:52Z.
- G4: launch call 18:41:54Z, returned 18:43:04Z; instance `i-08ee3febe82659221` (g6e.2xlarge), prefix
  `results/neurons/off/g4/1`, `--max-poles 202`, `--budget-min 439`, reaper deadline 2026-10-26T02:12:03Z.
- Commands: SPEC §9.4 L5 verbatim plus `--max-poles` (L4) and the computed budgets. `./infra/aws_pg/pg ps` at
  18:43Z shows both running. Roster: pre_q4b run (complete), q4b running, g4 running, o7 parked (dropped by L4).

### Progress (metrics.json `n_poles_done / n_poles_planned`; planned counts Arm B targets and controls: Q4B 156 + 12, G4 202 + 9)

- 18:48:31Z q4b/1 running 0/168 (updated 18:48:08Z); g4/1 running 0/211 (updated 18:47:38Z).
- 18:58:51Z q4b/1 3/168 (Arm B 1 of 4 done); g4/1 3/211 (Arm B 1 of 3).
- 19:03:40Z q4b/1 6/168 (Arm B 2 of 4); g4/1 unchanged 3/211 (updated 19:02:48Z).
- 19:08:41Z q4b/1 9/168 (Arm B 3 of 4); g4/1 6/211 (Arm B 2 of 3).
- 19:13:30Z q4b/1 unchanged 9/168 (updated 19:13:01Z); g4/1 17/211 (Arm B 3 of 3 done, Arm A started).
- 19:18:31Z q4b/1 29/168 (Arm B 4 of 4 done); g4/1 35/211.
- 19:23:20Z q4b/1 50/168; g4/1 52/211.
- 19:28:22Z q4b/1 69/168; g4/1 70/211.
- 19:33:12Z q4b/1 88/168; g4/1 88/211.
- 19:38:22Z q4b/1 107/168; g4/1 107/211.
- 19:43:12Z q4b/1 127/168; g4/1 126/211.
- 19:48:15Z q4b/1 149/168; g4/1 145/211.
- 19:53:05Z q4b/1 complete 168/168 (updated 19:52:43Z), STATUS not yet written; g4/1 164/211.

## 2026-10-25T19:56Z — q4b/1 complete (L7)

- `STATUS exit=0` seen 19:53:23Z; `metrics.json` status complete, started 18:46:46Z, updated 19:52:43Z; synced to
  `bank/off/q4b/1/`. Instance `i-04cc88b41f0f87bc1` no longer in `pg ps` at 19:54Z. Committed copies under
  `results/q4b/1/`: `metrics.json`, `controls.json`, `manifest.json`, `arm_b/*_teacher.jsonl`, `arm_b/*_samples.jsonl`.
- Model gates (`metrics.gates`, `controls.json`): G-known 3.0893088575 (abs diff 2.2e-5; failing input 1.852),
  G-det 0.0 (failing input 21.04), G-ident failing input 10.06, G-floor 31 of 31 pass with every failing input
  failing. `controls.json` is byte-identical to the preflight's; the L11N5238+ teacher and samples files are
  byte-identical to the preflight's (g6e.4xlarge there, g6e.2xlarge here).
- Per-pole job gates over 156 Arm A poles (from `metrics.json` only, no pair roles joined): G-fit 0 fail, G-ident
  0 fail, G-pc 65 fail (41.7%). SPEC §6 G-pc: above 30% the model's Arm A labels read "instrument not shown to
  fire"; §9.5 P5 says the gate is reported as the finding for that model. The analysis applies this rule
  (`neuron_off_analysis` PC_SHARE = 0.30); freeze and unblind run as specified.
- Throughput: 33,966,252 tokens over 3,939.54 forward seconds (8,622 tokens/s overall); stage times gates 45 s,
  Arm B 1,610 s, Arm A 2,301 s.
- The launch commit was 250e7b90; `git diff e5a5c33c 250e7b90` touches only `JOURNAL.md` and `results/pre_q4b/1/`, so
  the job code is the frozen code.

## 2026-10-25T20:05Z — Q4B freeze done; unblind blocked by an analysis-code defect

- `freeze` (SPEC §9.6 command, `--bank bank/off/q4b/1/out`) wrote `results/thresholds_Q4B.json`, committed by name
  at 6cbaa386 before any unblind attempt. FREEZE_OK: δ 0.0080750 nats, δ_c 0.00014755, δ_e 0.00017535; valid null
  pairs 4 of 33 (24 measured under `--max-poles 156`; 9 cancelled "not measured", 20 by G-pc); R-b morcos_room true
  (hw95 0.00566), R-c power 0.5485 → direction_room false; n = 5 failing input fails. Arm B m_B* (no sign flips):
  L11N5238+ 0.03253, L27N2924- 0.04724, L08N3398- 0.07003, L04N5165+ 0.06388, room true for all four.
- `unblind` (§9.6 line plus `--plan`, which analysis rule B7 requires and A13 ratified) raised before opening any
  bank file and wrote nothing (`verdict_Q4B.json` and `grid.md` do not exist):
  `json.decoder.JSONDecodeError: Unterminated string starting at: line 1 column 5261` at
  `infra/pg/neuron_off_analysis.py:727`, `pathlib.Path(vp["path"]).read_text().splitlines()`.
- Cause: the parent verdict file
  `/Users/abaybektursun/projects/interp_research-neurons-explain/bank/w5/verdict/samples/q1_<M>_poles.jsonl` (sha256
  matches the pairs file) holds U+2028, U+2029 and U+0085 inside JSON strings. `str.splitlines()` splits at them:
  Q4B 631 pieces against 600 records (G4 716 against 600, O7 713 against 600); `split("\n")` gives 600 records that
  all parse. The job's own JSONL files are ASCII (json.dumps escapes), so the other `splitlines()` calls (lines 635,
  642) read the bank correctly; only line 727 fails.
- Not fixed: the code and SPEC are frozen and this runner may not edit them. The fix is a code change plus a dated
  SPEC §13 amendment. Unblind and, to keep the SPEC's order, `armb_counts` are held for Q4B and G4. Nothing that
  reads a ONE pole's file or an Arm B target line has been run.
- Time correction: the two headings above stamped 19:56Z and 20:05Z were hand-written; the commits are 1c2b0924
  and 043e06b2 (git times), and `date -u` read 19:55:59Z right after the second. Later headings take `date -u`.

### Progress, continued

- 19:55:59Z g4/1 174/211 (updated 19:55:25Z).
- 20:00:53Z g4/1 193/211.
- 20:05:42Z g4/1 complete 211/211 (updated 20:05:10Z), STATUS exit=0.

## 2026-10-25T20:06:24Z — g4/1 complete (L7)

- Synced to `bank/off/g4/1/`; `metrics.json` status complete, started 18:46:49Z, updated 20:05:10Z; `pg ps` empty
  (no instance running). Committed copies under `results/g4/1/`: `metrics.json`, `controls.json`,
  `manifest.json`, `arm_b/*_teacher.jsonl`, `arm_b/*_samples.jsonl` (all ASCII).
- Model gates: G-known 3.0022768267 against banked 3.0023266724 (abs diff 5.0e-5 ≤ 0.005; failing input 4.7147,
  abs diff 1.712); G-det 0.0 over 4,096 positions (failing input 12.05); G-ident failing input (1.5·a, layer 2,
  pole L02N226-) 0.906; G-floor 29 of 29 constructible and pass (max 0.0), every failing input fails (minimum
  0.297); deterministic mode on, no op raised (P6 not triggered).
- Per-pole job gates over 202 Arm A poles (metrics.json only): G-fit 1 fail, G-ident 0 fail, G-pc 75 fail (37.1%,
  above the SPEC §6 30% line → "instrument not shown to fire"; P5).
- Throughput 44,195,265 tokens / 4,675.55 forward s (9,452 tokens/s overall); stages gates 48 s, Arm B 1,411 s,
  Arm A 3,241 s.

## 2026-10-25T20:12:33Z — instances terminated; instance-hours and cost per cell

- `./infra/aws_pg/pg ps` (fuelos, us-east-1) at 20:12Z: "no pg-lineage instances running". EC2 state:
  `i-04cc88b41f0f87bc1` terminated, `i-08ee3febe82659221` terminated (checked 20:12:07Z); the preflight's
  `i-0064aa1ae3fa09108` showed shutting-down at 18:35:58Z and its reaper's TerminateInstances call is in
  CloudTrail at 19:31:54Z.
- Instance-hours = CloudTrail `RunInstances` time → `STATUS` object LastModified on S3 (the job's last write before
  `shutdown -h now`); the shutting-down tail is not billed.

| cell | instance | type | RunInstances | STATUS written | wall-clock | instance-h | on-demand USD/h | USD |
|---|---|---|---|---|---|---|---|---|
| pre_q4b/1 | i-0064aa1ae3fa09108 | g6e.4xlarge | 18:21:47Z | 18:35:30Z | 0:13:43 | 0.229 | 3.00424 | 0.69 |
| q4b/1 | i-04cc88b41f0f87bc1 | g6e.2xlarge | 18:41:52Z | 19:53:13Z | 1:11:21 | 1.189 | 2.24208 | 2.67 |
| g4/1 | i-08ee3febe82659221 | g6e.2xlarge | 18:43:03Z | 20:05:36Z | 1:22:33 | 1.376 | 2.24208 | 3.08 |
| total | | | | | | 2.794 | | 6.44 |

- The pg records hold no price (`infra/aws_pg/config.py` `ONDEMAND_USD_PER_HR = None`; `pg ps` prints "(set
  price)"). The rates are the AWS Pricing API on-demand list prices (Linux, shared tenancy, US East (N. Virginia),
  effective 2026-10-01), queried 20:10Z. EC2 compute only; EBS and S3 not included.
- Against the SPEC §12 cap of 12 GPU-h: 2.79 instance-hours used. o7 not run (dropped by the L4 rule).

## 2026-10-25T20:21:41Z — DEVIATION (post-freeze, code only): JSON-lines parser fixed; no rule changed

- What: `infra/pg/neuron_off_analysis.py` gains `jsonl()` (split on "\n" only, blank lines dropped) used by unblind's
  read of the parent verdict file (line 727 before) and by `Bank.teacher` / `Bank.samples`;
  `infra/pg/neuron_off_core.load_classes` reads the same file the same way; one regression test (raw U+2028 inside a
  record). Commit 7f6f244d on `neurons/off-code` (code writer, at the coordinator's direction), merged here with
  `git merge --no-ff neurons/off-code` → d6f234a9. The code branch tip was 087c4672 (a merge of this branch's
  5d108311 into it); `git diff 5d108311 d6f234a9` touches only the three code/test files, and their content equals
  7f6f244d (`git diff 7f6f244d d6f234a9 -- infra tests` empty).
- Why: unblind raised at the old line 727 (entry above, 043e06b2); U+2028, U+2029, U+0085 inside the parent's JSON
  strings made `str.splitlines()` split records.
- Effect on frozen outputs: none. `freeze` never reads the verdict file, and every bank JSONL it reads is ASCII
  (`split("\n")` and `splitlines()` give the same row counts on all 12 Arm B files), so
  `thresholds_Q4B.json` (6cbaa386) and `thresholds_G4.json` (6db8629f) stand unchanged. No gate, threshold or label
  rule changed; the tag `neuronoff-freeze-1` stays on e5a5c33c.
- Offline gate rerun after the merge (`python -m pytest tests/test_neuron_off_core.py -q`, scratchpad venv
  `nvenv`): `65 passed, 2 warnings in 176.24s (0:02:56)` (64 before the fix, plus the regression test).
- Next: unblind once per model (Q4B, G4), then armb_counts, then `unblind --study`, as SPEC §9.6.

## 2026-10-25T20:24:36Z — unblind (once per model), armb_counts, study rows (SPEC §9.6)

- Commands (scratchpad venv `nvenv`, from the worktree root): `unblind --model <M> --bank bank/off/<cell>/1/out --pairs
  studies/neuronoff/plan/pairs_<M>.json --plan studies/neuronoff/plan/plan_<M>.json --thresholds
  studies/neuronoff/results/thresholds_<M>.json --journal studies/neuronoff/JOURNAL.md --out
  studies/neuronoff/results/verdict_<M>.json` for Q4B then G4, each run once; then `armb_counts` for Q4B and G4;
  committed at 6860c96e; then `unblind --study --results studies/neuronoff/results`, committed at be6ea622.
- Q4B Arm A: CANCELLED — "instrument not shown to fire (G-pc cancels more than 30% of poles); underpowered after gates
  (26 valid pairs, 4 valid null pairs)". G-pc cancel share 0.4167. M −0.000101 nats [−0.004477, 0.010809], δ
  0.008075; collateral M_c −2.53e-5 [−8.11e-5, 9.15e-5], δ_c 1.48e-4; energy M_e −5.79e-5 [−3.40e-4, 7.17e-4].
  G-bal B −0.0554 (pass; failing input −0.525 fails); G-n fails (26 < 60, 4 < 20). No refutation fired.
- G4 Arm A: CANCELLED — "instrument not shown to fire (G-pc cancels more than 30% of poles); underpowered after gates
  (40 valid pairs, 9 valid null pairs)". G-pc cancel share 0.3713. M −3.48e-5 nats [−0.008433, 0.005257], δ 0.013030;
  M_c 9.62e-6 [−6.81e-5, 5.45e-5], δ_c 1.20e-4; M_e −0.001781 [−0.009947, 0.005896]. G-bal B 0.0829 (pass; failing
  input 0.553 fails); G-n fails (40 < 60, 9 < 20). No refutation fired.
- Study label (own and collateral): MIXED (no model has an uncancelled headline; rule B11).
- Arm B (R1 verdicts, §5.5): Q4B L11N5238+ NOT-SPECIAL, L27N2924- NOT-SPECIAL, L08N3398- UNRESOLVED, L04N5165+
  NOT-SPECIAL (19 prompts; prompt 7 excluded); G4 L07N10202- NOT-SPECIAL, L06N599+ NOT-SPECIAL, L08N7823+
  NOT-SPECIAL. Room passed and ceiling held for all seven. Behaviour changed (§5.4): 0 of 7.
- Per-model detail, intervals and the positive-control breakdown are in `handoff/2026-10-25_run.md`.

## 2026-10-25T20:33:58Z — E1 exploratory re-read

- Code: `neurons/off-code` ee5a5fa0 (`infra/pg/neuron_off_exploratory.py`, command `e1`; outputs
  `results/q4b/1/exploratory_E1.json`, `results/g4/1/exploratory_E1.json`), merged into `neurons/off` with
  `git merge --no-ff neurons/off-code` → 35507ae4. The frozen analysis (`neuron_off_analysis.py`,
  `neuron_off_core.py`) and the frozen outputs are untouched by the merge. Offline gate after the merge
  (`python -m pytest tests/test_neuron_off_core.py -q`, venv `nvenv`): `68 passed, 2 warnings in 268.40s (0:04:28)`.
- Rule E1, as in the module docstring (coordinator, 2026-10-25), exactly: "the per-pole G-pc gate is replaced by a
  per-model pooled positive control: mean over ALL held-out positions of all Arm A poles of ΔNLL_layer must be >=
  0.05 nats, and its registered failing input (the same pooled statistic computed on the identity readout, which must
  be < 0.05) must fail; floor 0.05, ceiling: pooled mean <= the known-number layer-0 pooled value (+1.71 G4 / +1.85
  Q4B), cancelled above. Every other rule (B1-B12, δ freeze from the same thresholds files, the labels, the subset
  rows, R-b/R-c room checks) is unchanged. Poles are no longer cancelled individually by G-pc; poles cancelled by
  G-fit, G-ident or not-measured stay cancelled." The docstring's E1.a–E1.g state how the banked data meets the rule
  (pooled over each pole's first 10 held-out contexts, the only positions banked).
- Reading (director): the `regated_nulls` block is E1's reading. The pooled control replaces G-pc on pairs and null
  pairs alike, so the null pairs that set δ are re-gated under E1 by the same rule as the pairs. The frozen-nulls
  block (`result`, δ and null pairs as frozen in `thresholds_<M>.json`) is kept in the file for transparency.
- E1 is never the headline. The frozen rule decides: both models' Arm A labels stay "instrument not shown to fire"
  (SPEC §6 G-pc, §9.5 P5) with G-n failing, and the study label stays MIXED.

## 2026-10-25T21:03:44Z — D1 stamp fix and E2 merged; closeout written

- `neurons/off-code` 4a5de55a (code-only deviation D1: cancellation stamps propagated into `_v2` copies of the
  verdicts, construct counts, grid and E1; Arm B interval-against-margin wording; "instrument not shown to fire" for
  a pole whose clean activation stays below 0.1 of its banked maximum; plus exploratory E2) merged with
  `git merge --no-ff` → cb184543. Offline gate after the merge: `72 passed, 2 warnings in 309.66s (0:05:09)`.
- Check of D1: across the six original/`_v2` file pairs, 2,208 shared numeric fields, 0 differ; `_v2` adds 7
  `pole_activation_max_frac` fields. The frozen outputs (`verdict_<M>.json`, `armb_counts_<M>.json`, `grid.md`,
  `thresholds_<M>.json`) are unchanged since be6ea622; SPEC, SCHEMA, plan and prompts unchanged since e5a5c33c.
- E2 (chosen after unblinding, not the headline), `results/<cell>/1/exploratory_E2.json → relative_D`: Q4B +0.255
  [−0.489, +0.676] over 70 pairs; G4 +0.083 [−0.490, +0.654] over 89 pairs.
- Handoff line fixes from the review at 77a440c4. Closeout: `results/RESULTS.md`, `CLOSEOUT.md`, `README.md`.
