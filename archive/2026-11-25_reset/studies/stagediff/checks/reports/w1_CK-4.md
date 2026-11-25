CHECKER: CK-4 leakage-blinding   WAVE: W1   VERDICT: FLAG
EVIDENCE: infra/pg/stagediff_items.py:contamination() `if len(probe) >= min_chars` (24) — ~150 of the 793 banked prompts (75 B1-beh; order-ops 44 / multilingual 31 / typo 1) were counted in n_prompts but never substring-tested.
EVIDENCE: s3 w0/smoke-C4/3/out/fit/metrics.json:controls.contamination — n_prompts 793, n_hits 0; fit corpus train sha 707ea59c (64), trace corpus validation sha 2ca99dba (200) — disjoint by split.
EVIDENCE: infra/pg/stagediff_items.py:load_sets — discovery == n//2 for all six sets (46/53/27/51/48/48), halves disjoint, 550 unique hashes, stable across loads.
EVIDENCE: studies/stagediff/JOURNAL.md:"PREDICTIONS recorded 2026-09-05T02:21:21Z" — w3/ empty, so predictions precede every W3 artifact; but w1/bat-C0/1 metrics.json landed 02:20:15Z, 66 s before the stamp, contradicting "before any W1 full-battery number was read".
EVIDENCE: SPEC.md §6 byte-identical across 2fdb430c..c02d7137; §15.11–15.15 sat under the 2026-09-04 heading; bank_records emits discovery counts only to events.
FLAG DETAIL: The leakage control reported "0 hits over 793 prompts" but the 24-char floor silently excluded every short prompt, so stated coverage exceeded tested coverage by ~19 %.
FIX: Test every prompt and bank n_tested; re-run on the W2 fit cells; date the §15 entries correctly.
(Explore subagent, 2026-09-05T02:42Z. RESPONSE same day, commit 47bc09b3: contamination tests every prompt with n_tested/n_short banked (§15.16); §15 dated heading added; journal correction entry added — the predictions are the §11 grid of 2026-09-04, a single checkpoint's discovery numbers carry no hop information, no confirmation number was read.)
