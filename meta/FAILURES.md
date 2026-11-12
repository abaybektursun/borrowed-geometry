# FAILURES: classes of error in code and infrastructure that are not yet removed

Every error, bug and failed run is a signal. The response is to remove its cause: change the code or the infrastructure so the
class cannot happen, or delete the instruction, note or file that caused it. Adding a rule to a document is not a fix. A row
stays here only while the cause is still in place; when the code change lands, the row is deleted (git keeps the history).
Research-process failures go to `meta/META.md`.

| class | seen as | the code or infrastructure change that removes it | state |
|---|---|---|---|
| A secret printed to a log | The Hugging Face token in five seeding logs | Scripts fixed (`171b772a7`: tracing off around the export). Still in place: the token itself and the stored log versions | the owner's: rotate the token; then the log versions are removed |
| Code read against one library version and run on another | The local test environment has transformers 5.22.2, the instance runs 4.57.3 | Either a local environment built from the same pin file as the instance (needs the owner's approval: it downloads packages on the laptop), or the local test run executed inside the instance's own environment on a small CPU instance | needs a choice |
| Results could be saved per phase | `diff_2`'s first build, caught in review | One decode-loop helper that writes each row as it is produced; no other write path | not started |
| A known answer that any input passes | `dist_1`'s checks 17 to 20 passed for any loaded model | Each known answer is registered in code with the input that must make it fail, and the local test run runs that input | not started |
| A local test run that takes 20 minutes | `select_3`: three small changes each waited on a full run of all 21 checks, about an hour in all | Partly removed (`5909c35ba`: `--part` runs one part; `select_1` alone 440 s). Still in place: `select_3` alone takes about 1,100 s, because its checks need the earlier parts' stored products and send greedy's 1,048 sets through the stand-in service. Change: a new run's checks are built runnable alone from its first commit (asked for in `route_1`) | partly removed |
| A run's time estimate leaves out startup and fitting | `diff_3` Run H: estimated 55 minutes, ran over 70 | The plan step adds the measured startup and fit times of the last run of the same kind | not started |
| A printed sentence decided by float rounding at zero | `select_3`: the raw-script sentence printed "mixed" because one lower interval end was 1.7e-18 and the other 0.0 | One helper rounds interval ends to 9 decimals before any comparison with 0; every sentence uses it | being built with `route_1` |
| The launcher prints its first 25-minute lease under the name `deadline_utc` | The coordinator moved a shutdown schedule that needed no change (2026-11-12, the `select_3` read; the schedule in force was 15 minutes later than the printed time) | In `infra/aws_pg/pg.py`, which every study shares, so not changed from this study: when `lease` is true the printed key says it is the first lease. The time in force is read with `pg audit` | proposed; shared code |
