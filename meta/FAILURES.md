# FAILURES: classes of error in code and infrastructure that are not yet removed

Every error, bug and failed run is a signal. The response is to remove its cause: change the code or the infrastructure so the
class cannot happen, or delete the instruction, note or file that caused it. Adding a rule to a document is not a fix. A row
stays here only while the cause is still in place; when the code change lands, the row is deleted (git keeps the history).
Research-process failures go to `meta/META.md`.

| class | seen as | the code or infrastructure change that removes it | state |
|---|---|---|---|
| Every agent task leaves a 1.4 GB working copy | 37 merged working copies, about 50 GB; the laptop fell to 8 GiB free twice in one day | One reusable working copy per role (documentation, audit, literature), created or reset to the study tip by one script and removed by it after the merge | not started; removed by hand 2026-11-11 |
| A secret printed to a log | The Hugging Face token in five seeding logs | Scripts fixed (`171b772a7`: tracing off around the export). Still in place: the token itself and the stored log versions | the owner's: rotate the token; then the log versions are removed |
| Code read against one library version and run on another | The local test environment has transformers 5.22.2, the instance runs 4.57.3 | Either a local environment built from the same pin file as the instance (needs the owner's approval: it downloads packages on the laptop), or the local test run executed inside the instance's own environment on a small CPU instance | needs a choice |
| Results could be saved per phase | `diff_2`'s first build, caught in review | One decode-loop helper that writes each row as it is produced; no other write path | not started |
| A known answer that any input passes | `dist_1`'s checks 17 to 20 passed for any loaded model | Each known answer is registered in code with the input that must make it fail, and the local test run runs that input | not started |
| A local test run that takes 20 minutes | `select_3`: three small changes each waited on a full run of all 21 checks, about an hour in all | The test file runs only the checks of the part that changed (one command per part), and the full run only before a commit that touches shared code | not started |
| A run's time estimate leaves out startup and fitting | `diff_3` Run H: estimated 55 minutes, ran over 70 | The plan step adds the measured startup and fit times of the last run of the same kind | not started |
