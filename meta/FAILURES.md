# FAILURES: classes of error in code and infrastructure that are not yet removed

Every error, bug and failed run is a signal. The response is to remove its cause: change the code or the infrastructure so the
class cannot happen, or delete the instruction, note or file that caused it. Adding a rule to a document is not a fix. A row
stays here only while the cause is still in place; when the code change lands, the row is deleted (git keeps the history).
Research-process failures go to `meta/META.md`.

| class | seen as | the code or infrastructure change that removes it | state |
|---|---|---|---|
| A job module can skip entering the study's environment | `chain_1` exited 1 at start, 2026-11-11 (4 instance-minutes) | The launcher enters the environment for every job, in one place; no module has to remember it | being built |
| A secret printed to a log | The Hugging Face token in five seeding logs | Tracing off around the export in the three seeding scripts; then the owner rotates the token and the log versions are removed | being built (scripts); rotation is the owner's |
| A launch command kept as prose | `diff_3` Run H had none in the notes | One launch script per run, produced by the build; notes point at it | being built |
| Hand-written wait loops | Two waiters matched each other with `pgrep -f` | One `bg_wait.sh` that waits for a run's STATUS object | being built |
| Dry-run output grows without bound | 29 GB removed by hand at 2.5 GiB free | Each dry run writes to a temporary folder it removes on success, and refuses to start under 10 GiB free | being built |
| Code read against one library version and run on another | Hook lines cited from the laptop's version, not the pinned one | The local dry-run environment holds the pinned versions | being scoped |
| Results could be saved per phase | `diff_2`'s first build, caught in review | One decode-loop helper that writes each row as it is produced; no other write path | not started |
| A known answer that any input passes | `dist_1`'s checks 17 to 20 passed for any loaded model | Each known answer is registered in code with the input that must make it fail, and the dry run runs that input | not started |

Removed in code already, so not listed: rows that do not describe themselves (`f1a51b89a`); controls sharing one random draw
and maps with untested orientation (`b5c1a06df`, `988d97f76`); scoring that accepted copies (strict scoring in every job since
the first audit).
