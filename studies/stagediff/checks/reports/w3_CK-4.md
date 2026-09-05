CHECKER: CK-4 leakage-blinding   WAVE: W3   VERDICT: FLAG
EVIDENCE: results/w2/fit-*/1/out/metrics.json:controls.contamination — all 8 cells post-§15.16 (n_hits 0, n_tested 793 == n_prompts, n_short 151).
EVIDENCE: infra/pg/stagediff_items.py:load_sets — per-set discovery/confirmation overlap 0 (46/47, 53/54, 27/28, 51/51, 48/49, 48/48), hashes unique.
EVIDENCE: JOURNAL.md:51 — PREDICTIONS 2026-09-05T02:21:21Z precedes the earliest W3 started_utc 03:56:10Z and the earliest W3 S3 object 03:55:01Z.
EVIDENCE: SPEC.md §6 sha256 identical at stagediff-freeze-1 and HEAD; the diff touches only the title, the status line, §12 and §15.17–19.
EVIDENCE: SPEC.md §15.17–19 sat under a header asserting "before the freeze tag" and 18/19 carried no date.
FLAG DETAIL: Three post-freeze instrument/lane amendments were filed under a pre-freeze header without per-entry timestamps.
FIX: Open a dated "after tag" group with per-entry UTC stamps; leave §6 untouched.
Blinding sub-check passed: no confirmation number in any events.jsonl, job.log or readouts; the only "confirmation" key is inside `sealed`.
(Explore subagent, 2026-09-05T05:34Z. RESPONSE same hour: §15 now has an "AFTER tag … BEFORE the unblind" header and commit timestamps on 17, 18, 19 (commit below).)
