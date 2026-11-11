# META: how the research and its infrastructure are run

Not what was found (each study's journal) and not incidents (`infra/**/operations/`). One short dated entry per review, newest
first: what was observed, the cause, the one change, how the next entry checks it. Written by the `meta-review` skill.

## 2026-11-11 · infrastructure · first measurements (BYTEGRAFT, four runs)

- **Observed** (`map_1`, `diff_1`, `diff_2a`, `diff_2b`; each run's `out/args.json` `utc`, `out/dmon.log`, `metrics.json` step
  `seconds`): launch to job start 7.1 to 8.7 minutes. Mean GPU utilization 54 to 59%: decodes run one item at a time through three
  models. Every run reloads the models (about 50 s), repeats the same known answers (about 65 s) and refits the same maps (265 to
  345 s). Brief to launch 50 and 58 minutes (`diff_2`, `diff_1`): each new question was new code in one job file (now 3,807 lines,
  dry run 2,529), a review and a fix round. The 32-vCPU quota fits four g6e.2xlarge; at most two ran at once.
- **Not measured yet:** dry-run duration; whether batched decoding is correct under the join's hooks.
- **Change:** none made yet. Candidates by expected gain: batch the decodes; store fitted maps and reuse them by gate; ask a new
  question through the instrument server when its operations suffice.
- **Next entry checks:** utilization, and minutes from decision to first GPU second, for the next run.

## 2026-11-11 · research · we re-derived a published method (BYTEGRAFT)

- **Observed:** three runs (`map_1`, `diff_1`, `diff_2`; 3.97 instance-hours) and about six hours of builds, reviews and audits
  ended at proxy tuning (2401.08565), which is published across tokenizers at the byte level (2506.14123 §4.4). The owner's outside
  check found the second paper. Eight literature passes had not.
- **Cause:** (1) the passes searched our framing and hidden-state variants, never the conventional method's name with our
  setting's properties. (2) They recorded what papers claim, not which experiments they ran, so no planned run was set beside a
  published table. (3) The conventional comparison was listed as owed since pass 7 and was run last, after two runs built on the
  new form.
- **Change:** the literature step returns each close paper's experiments (models, data, metric, numbers) and one line per planned
  run: "differs in X" or "replicates it: do not run". The strongest conventional method goes into the first run of a new line.
- **Next entry checks:** for every run since, the published experiment it was set beside before launch.
