# DEPTHOFF — can the released policy's depth pathway be switched off at inference?

**Closed 2026-09-11.** Read [`CLOSEOUT.md`](CLOSEOUT.md) first; it has every number with its artifact.

**The answer.** `MolmoAct2-Think-LIBERO` completes just as many standard LIBERO tasks with its depth block
not generated at all — **195 of 200 against 194 of 200** — and that saves **54.5 %** of per-call inference
time. The pre-registered rule returns `no_loss`, and no single one of the 200 episodes, flipped, would change
that verdict.

**Why it is not a vacuous null.** Swapping another task's camera image into the same policy on the same
episodes takes it from 194/200 to **0/10**. The image is decisively load-bearing; the depth block built from
it is not.

**The operative caveat.** "Switched off" has to mean *not generated*. Forcing the 36 per-layer depth scalars
to zero while still generating the block saves **no compute at all** and is worse on every axis — 191/200,
13 flipped episodes against the noise floor's 6, and a median **+8 steps** to reach success. That arm's
verdict is `inconclusive`, not equivalent.

## Files

| file | what it is |
|---|---|
| [`CLOSEOUT.md`](CLOSEOUT.md) | the result and what it means; read first |
| [`SPEC.md`](SPEC.md) | the pre-registration, frozen at `depthoff-freeze-1` before any rollout |
| [`CLAIMS.md`](CLAIMS.md) | one line per load-bearing claim with its artifact and status |
| [`JOURNAL.md`](JOURNAL.md) | what happened, in order, including what went wrong |
| [`results/RESULTS.md`](results/RESULTS.md) | generated from `results/verdict.json`; never hand-edited |
| [`results/verdict.json`](results/verdict.json) | the single source every document and figure reads |
| [`results/figures/`](results/figures/) | five panels, all generated from `verdict.json` |
| [`handoff/critic_prompt.md`](handoff/critic_prompt.md) | the adversarial brief, written before the numbers existed |
| [`handoff/2026-09-11_closed.md`](handoff/2026-09-11_closed.md) | what to do next |

## Code

`infra/pg/depthoff_rules.py` (the frozen rules, 21 planted cases), `infra/aws_pg/jobs/depthoff_loop.py` (the
job), `infra/aws_pg/jobs/depthoff_dryrun.py` (the offline gate), `scripts/depthoff_report.py` (pooling and
the generated table), `scripts/depthoff_check.py` (the consistency sweep), `infra/pg/depthoff_figures.py`.

## Reproduce

```
.pgvenv/bin/python -m infra.pg.depthoff_rules             # 21 planted cases, all branches
.pgvenv/bin/python -m infra.aws_pg.jobs.depthoff_dryrun   # the offline gate
.pgvenv/bin/python scripts/depthoff_report.py --results studies/depthoff/results
.pgvenv/bin/python scripts/depthoff_check.py --study studies/depthoff
```

## The two things this study is careful about

**A per-suite verdict is not a verdict.** Each of the four suite jobs banks 50 paired episodes, and at 50
pairs even *perfect* agreement leaves a 7.1-point bound — wider than the frozen 5-point margin. The offline
gate caught this before any GPU ran. Only the pooled 200 decides, which is why `scripts/depthoff_report.py`
exists and why per-suite rates are labelled `NOT_A_VERDICT`.

**An interval wider than the margin can only read `underpowered`.** It can never read `no_loss`. DEPTHOPEN's
three arms and POSTCHECK's base-model cell are the precedents for that error, and the rule that prevents it
was gated on planted numbers in both directions before the first rollout.
