# N13 state

Written 2026-11-05T19:00Z by the N13 executor.

**Roster: 0 run, 0 parked, all unrun.** That is 31 MATH-500 arm runs (30 unconditional, 1 conditional), 11 GSM8K arm runs,
R0, R1 and the smoke. No instance is open: all five R0 instances read `terminated`, and `pg audit` is clean. Spent: 1.222
GPU-h (`infra/aws_pg/operations/2026-11-05_next_n13_r0.md`).

## Where things stand

- R0 was attempted five times (`results/next_n13/s2setup-01` to `-05`). None reached olmes generation. G-KNOWN was not
  evaluated, and no smoke ran. Causes and changes are in `studies/next/07_PICKS/N13_OFFLINE_GATE.md` §"R0 record,
  2026-11-05". Small result files are in `studies/next/n13/r0/`.
- Attempt 5 passed every setup gate on the instance:
  - G-GRADER, with `dollar_both` (equal to the laptop values);
  - all 6 shard hashes;
  - G-INIT (a);
  - G-TEMPLATE, 500/500.
- The blocker is the registered olmes command. On olmes' own pins (vllm 0.11.0, lm_eval 0.4.3) it cannot run: vLLM
  rejects `trust_remote_code` None, and lm_eval calls a `generate(prompt_token_ids=...)` signature that vLLM 0.11.0 no
  longer has. Spec amendment A18 sets out the choice.
- Amendments: `studies/next/07_PICKS/N13_SPEC.md` §"Amendments before freeze 1, 2026-11-05", rows A1 to A18.
- Freeze 1 is not tagged. The head reviews the amendments first.

## Amendment rows that need the head's approval

- **A1. The grading rule of §2.4 item 3.** It is replaced by `dollar_both`: the gold is wrapped the same way as the
  answer. The head decided to amend; the exact text needs approval. Evidence:
  - the registered rule gives 392/500 golds equal to themselves, with 51 golds parsing to nothing;
  - `dollar_both` gives 500/500 and 24/24 planted equivalent pairs.
- **A2. PC-ART.** The rule J_round(synthetic) < 0.4 is replaced by the whole H_artifact rule, which must return
  SUPPORTED on P+ and REFUTED on P−. P− is the registered failing input: 3,523 neurons moved 8 bf16 steps. J_sp is added
  as an exploratory readout. This changes a registered rule. Room on stand-ins is in `amendments/pcart_room.json`; the
  code changes after approval.
- **A4. DARE kept-count tolerance.** "Within 0.1% of P_k" becomes "within 4 binomial standard deviations". This changes
  an asserted tolerance.
- **A10. Empty `Answer:` lines.** They are skipped, and extraction falls to the last box. This changes the extraction
  rule; the code changes after approval.
- **A14. Where R1 runs.** It moves to the start of the S3 launch, as the code already does. This settles an open
  decision.
- **A18. The G-KNOWN engine.** Either (a) the registered `--model-type hf` branch, at about 5 to 9 GPU-h for R0 and
  above the 280-minute budget, or (b) an engine amendment, at about 0.5 to 1 GPU-h. Option (b) passes
  `trust_remote_code` false and wraps the legacy generate call. The executor recommends (b).

## Code changes since `n13-gate-1`

The job-file changes below are uncommitted, in worktree `interp_research-n13`. Branch `n13` has one new commit, the
head's launcher fix.

1. `infra/aws_pg/jobs/n13_setup.py` `venv_olmes`:
   - installs `python3.12-dev` and asserts that `Python.h` exists;
   - installs olmes with `pyarrow==23.0.1` and asserts that version;
   - compares the olmes pins with `n13_known.release`;
   - runs `import oe_eval.run_eval` under the olmes venv.
2. `infra/aws_pg/jobs/n13_known.py`:
   - `release(v)`: version tuples with trailing zeros dropped;
   - `check_config` compares pins with it;
   - `run` puts `/opt/olmes-venv/bin` first on the olmes subprocess's PATH.
3. `infra/aws_pg/jobs/n13_gen.py`: puts `/opt/n13/bin` first on the generation child's PATH.
4. Cherry-pick `6429693f6` of the head's `841432df7` (`infra/aws_pg/pg.py`: a per-launch tarball directory). This one is
   committed on branch `n13`, as the head instructed.
5. The offline gate was rerun after each change: `N13_DRYRUN_OK`, 74 of 74
   (`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/5fa97882-3e2c-4d6c-9dab-49b9a1604fdb/scratchpad/n13_dry_r0fix3_log.txt`).

Uncommitted files for Fable to review:

- the three job files above;
- `studies/next/07_PICKS/N13_SPEC.md` (the amendments section);
- `studies/next/07_PICKS/N13_OFFLINE_GATE.md` (the R0 record);
- this file;
- `studies/next/n13/amendments/` (`grader_recount.{py,json}`, `pcart_room.{py,json}`);
- `studies/next/n13/r0/`;
- `infra/aws_pg/operations/2026-11-05_next_n13_r0.md`.

## Exact next action

The head decides A18. Then:

1. Implement the chosen option in `n13_known.py`, plus `n13_dryrun.py` if the command changes, and rerun the offline
   gate.
2. Launch R0 as `s2setup-06`, with the manifest `infra/aws_pg/steps/n13_s2setup-01.json`:
   - under (a), the `r0_known` args gain `--model-type hf`, and `--budget-min` must rise to about 1.3 × the new
     projection;
   - under (b), `--budget-min` stays at 280.
3. After the launch, check the uploaded tarball's hash against the worktree. Poll `metrics.json` only.

## Resume steps

1. Read `studies/next/07_PICKS/N13_OFFLINE_GATE.md` §"R0 record" and `N13_SPEC.md` A18.
2. Run `aws s3 ls s3://pg-lineage-769063704696/results/next_n13/s2setup-06/ --profile fuelos --region us-east-1`. It
   must list nothing.
3. Upload the manifest as `steps.json` to that prefix and launch with `--detach`. Use g6e.2xlarge, falling back to
   g6e.4xlarge. Expect capacity retries.
4. Apply G-KNOWN from `out/r0_known/metrics.json` → `G-KNOWN` (`value`, `pass`, `failing_input`).
5. Run the read script on the smoke banks: throughput, cap C, ten raw examples, the A10 count, and the projection with
   the park order. The script is at
   `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/5fa97882-3e2c-4d6c-9dab-49b9a1604fdb/scratchpad/n13_r0_poll/r0_read.py`,
   checked on the dry-run tree.
