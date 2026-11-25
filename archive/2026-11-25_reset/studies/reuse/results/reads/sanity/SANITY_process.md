# Process sanity check: SPEC4, ALWAYSON, SPEC5 (2026-11-02)

The freezes were honest, but in all three studies the result documents were written before the different-model read. The read was the step that caught the most: 94 corrections across the three studies, two of them to decision sentences. Every freeze tag precedes its first artifact, and 22 of 24 traced numbers resolve exactly to their artifacts. The defects sit in the pre-freeze checks and after unblinding. SPEC5 dropped a registered control at freeze, read its rules through the recount after its gates failed, and designed amendment 5b with those values in view. SPEC4's headline M2 outcome rests on one of two conflicting frozen wordings.

Scope: SPEC4 (`reuse-freeze-4`), ALWAYSON (`alwayson-freeze-1`), SPEC5 (`reuse-freeze-5`, `reuse-freeze-5b`), journal entries of 2026-11-02 from 00:20 CST, the operations records, and the git history of `research/reuse`. Read-only. Times: commits and file mtimes are PST (UTC−8); journal labels say CST (UTC−6); artifacts are UTC. The provenance trace is `process_trace.py` with its output in `process_trace.txt`, both in this directory. Severity scale: **invalidates a claim**, **weakens a claim**, **weakens the process**, **cosmetic**.

---

## 1. Freeze before data: holds for all four tags

| spec | tag time (UTC) | first artifact `started_utc` | gap |
|---|---|---|---|
| SPEC4 | 16:09:25Z (commit `38586ebda` at 06:50Z) | `birth/1/t15` 16:17:07Z | 8 min |
| ALWAYSON | 21:08:32Z (`ca772e13e`) | `alwayson/results/1` 21:14:37Z | 6 min |
| SPEC5 | 22:17:33Z (`040fb4b5d`) | `dating/1/t00` 22:25:02Z | 7 min |
| SPEC5 5b | 23:36:19Z (`662378238`) | `dating/2/t00` 23:41:44Z | 5 min, but after the `dating/1` data and its verdict |

- `SPEC4_birth.md` has no commit after `38586ebda`.
- ALWAYSON's only post-freeze change (`225d5e06f`) is an errata section appended below the frozen text.
- SPEC5's only post-freeze change (`3295eeb11`) is the appended amendment 5b.
- `verdict_birth.py` is unchanged since `91afec89d`, before the freeze.
- `verdict_alwayson.py` is unchanged since `5e357bccb`, before the freeze.
- `verdict_dating.py` changed after the freeze only to add `--scale-run` (`073057150`). The frozen verdict output (mtime 15:25:01 PST) predates that change (15:35:50 PST).
- The §5 and §7 prediction tables are in the frozen texts. The journal restates them verbatim before the SPEC4 and SPEC5 verdicts. I diffed both tables: equal. The SPEC4 restatement was committed 2 min before the verdict output (`1d272ae7e` 11:14:28, verdict 11:16:50). The SPEC5 restatement was committed 2 s before it (`fb83269e0` 15:24:59, verdict 15:25:01).
- ALWAYSON's predictions were not restated in the journal before its verdict. They exist only in the frozen spec. This is cosmetic.

Rule: CLAUDE.md "Before any compute" 5. Status: followed. Severity: none, except the 5b case, which is finding 3.

## 2. Result documents were written, and studies called closed, before the different-model read

Rules: CLAUDE.md Process 2 ("Write the result document after the adversarial audit, not before"); Provenance 3 ("A different model reads the artifacts before any result is closed"); SPEC4 §12.7 to 12.8 and SPEC5 §9.5 order the read before the Results.

| study | results committed | read report | corrections committed | items |
|---|---|---|---|---|
| SPEC4 | `c7079a7c8` 11:44 PST, message "SPEC4 (birth) closed", with RESULTS, REVIEW, NOTE, POST, POST_full, README | not banked (`READ_birth.md` "in the session scratchpad", REVIEW_birth.md:3) | `8014b04d7` 12:20 PST | 37 (11 must-fix) |
| ALWAYSON | `6590da6ef` 13:30 PST; journal 15:35 CST: "Decision: … different populations" | `read/READ_alwayson.md` mtime 13:42 PST | `225d5e06f` 13:44 PST | 27 |
| SPEC5 | `e200534e7` 17:06 PST, Results 32–37 | `read/READ_dating.md` mtime 17:25 PST | `3aaeffd6b` 17:32 PST | 30 |

Each read changed the meaning of the write-up, not only wording:

- **SPEC4.** R1's history was wrong. "For the first time" was wrong. A mechanism was stated as measured that was never measured.
- **ALWAYSON.** "Different populations" was withdrawn; it had been the decision sentence.
- **SPEC5.** The amendment had been presented as the rule reading. The central sentence held only for the median scale statistic. b_act turned out not to date anything.

The coordinator's own REVIEW documents were written by the model that ran the study, and they agreed with the first drafts. The read is the only step that caught these errors. Severity: **weakens the process**. No current claim is wrong because of the order, but each first draft carried a wrong headline until the read. ALWAYSON's wrong decision stood in the journal for 14 minutes.

## 3. SPEC5: rules read after the gates failed; 5b designed with the values in view; labels incomplete

Rules: CLAUDE.md "Before any compute" 5; research-spec "never reinterpret a frozen rule after seeing the result"; "the frozen rule still decides the headline."

What happened, in order:

1. The frozen verdict failed the scale and anchor gates. It printed "not read" for D1 to D3 (`dating/verdict_dating.json`).
2. The recount computed D1 to D3 anyway, on the failed scales and on both sets, including the 91 fresh (confirmation) cases.
3. The journal entry committed at 15:26:36 PST printed those values and an "exploratory" central sentence (JOURNAL.md:2070: "D1 would read 0.57 [0.50, 0.64] and 0.56 [0.46, 0.66] … D3 would read 0.06 …").
4. Amendment 5b, which redefines s_P(t) (the input of every rule), was committed 43 s later (`b46018b7e` 15:26:36 → `3295eeb11` 15:27:19 PST).

The 5b definitions were therefore fixed with the would-be rule values on the confirmation set in view. The Opus read correctly relabelled 5b an exploratory deviation (RESULTS.md:106, REVIEW_dating.md:5, POST_full.md:79, README.md:11, NEXT.md:35).

Places that still present 5b as a rule reading:

- `SPEC5_dating.md:93`, the amendment text, says "Every other definition and rule … is read under the 5b scales" and "The §7 predictions stand as written for the 5b read." It never says exploratory. Its stamp "17:50 CST" is later than the 5b launch at 17:36:41 CST (finding 11).
- `dating/amend5b/GRID5.md` fills "§10 grid and §7 predictions" under 5b. The word "exploratory" appears 0 times.
- `dating/figures/amend5b/fig1_dating.png` panel 3 prints "D1 0.50 [0.42, 0.58]; fresh: D1 0.56 [0.45, 0.66]". The footer reads "SPEC5 amendment 5b". It has no exploratory label and does not mention that the mean scale reverses D1. The journal (JOURNAL.md, 19:55 CST entry) kept the figure because "its numbers stand". CLAUDE.md Provenance 4 says figures keep the old verdict silently, and this one did.
- Result 37 (RESULTS.md:115) grades the §7 predictions on the 5b values ("D3 refuted") without saying they are exploratory. It also says each of four rows lies outside its predicted interval, while its own text gives r_O 0.792 "inside both".

Severity: **weakens the process**. The headline is right: the frozen outcome is an instrument artifact. Three artifacts and the spec still carry the pre-read label.

## 4. SPEC5: a registered control was dropped at freeze without an amendment

Two parts of the frozen SPEC5 promise a global scale:

- §6 "Reported, no rule": "the same statistics with s_P replaced by the median |ā| of the layer (a global scale)".
- §8: this global scale is the mitigation for the threat "the scale s_P is itself a rank-based quantity".

The frozen verdict code already hard-codes the global scale as unavailable (`git show reuse-freeze-5:studies/reuse/scripts/verdict_dating.py`, line 367): `rep["global_scale"] = {"available": False, "reason": "… T_0..T_4 and T_14 have none …"}`. The job never captures ā at those loads. The spec was frozen still promising the control.

Result 37 admits it after the fact ("§6's registered control … was not delivered"). This is the control that addresses what sank the 5b reading: the Opus read showed that the median and the mean of the same 50 contexts give opposite D1 and D2 outcomes.

Rules: research-spec principle 13 ("At freeze, check every function, flag, file and shape against the tree"); CLAUDE.md Instruments 3. Severity: **weakens a claim**. SPEC5 had no registered scale control against which to read r_J.

## 5. SPEC5: both failed gates were knowable before compute, and the load that could show them ran last

- **Scale gate.** The gate compared the job's 256-token capture with the harvest bank's full-window `exemplar_a.npz`. The spec justified the bank by the known-number gate (§2: "the known-number gate … is the equivalence check"). That gate tests 16 different contexts, so it says nothing about the scale contexts.
- **Anchor gate.** The tolerance was set at 1e-2 per case while the frozen text itself says "SPEC4 ran on a different card" (§5). The result was 17 of 240 cases over the line, maximum 0.028.
- **Load order.** The scale gate is readable only at T_15. The pipeline ran t00 to t15 in grid order (`infra/aws_pg/steps/reuse_dating.json`), so T_15 came last. SPEC4 ran T_15 first (`reuse_birth.json`). With T_15 first, the 16-of-183 scale mismatch would have been visible after one load, about 6 minutes, instead of after 1.06 h.
- **Cost.** The repair (5b) cost 1.29 h, more than half of SPEC5's 2.35 instance-hours. By the program's own rule it could produce only exploratory readings.

Rules: CLAUDE.md "Before any compute" 4 (the first GPU run reproduces a known number before new numbers are trusted); research-spec principle 13. Severity: **weakens the process**. The cost was 1.29 h.

## 6. SPEC4: H_hub's refutation depends on which of two frozen wordings is read

- `SPEC4_birth.md:38`, the §1 table, says H_hub is refuted when "the T_15 null′ interval [lies] above the birth null′ interval by 0.05 or more (M2)".
- `SPEC4_birth.md:75`, §3.2 M2, says "T_15 higher by 0.05 or more without overlap". This reads as a difference of medians.
- `verdict_birth.py:635–639` implements the §3.2 reading.
- Observed (`verdict_birth.json → rules.M2`): medians 0.0646 and 0.0120, so the difference is 0.0526 and passes the §3.2 line by 0.003. The intervals are [0.0337, 0.0881] and [0.0023, 0.0239]. The gap between them is 0.0098, so under the §1 wording M2 does not refute H_hub.

Neither the REVIEW nor the Opus read nor the RESULTS mentions the conflict. Result 27 (RESULTS.md:94) already calls the refutation "a point outcome" with "40 to 53% of draws under the 0.05 line". That number has no artifact (finding 10). Severity: **weakens a claim** (Result 27's headline).

## 7. Rule implementations against the spec text (spot-check)

- **R1c, R1c15** (`verdict_birth.py:617–623`): match §3.2. They compare the I′ interval with the null′ interval for overlap and read only behind the room gate. R1c also needs the positive-control and cancel gates, which is stricter than the spec.
- **S1** (`verdict_birth.py:664–669`): matches §3.3. The rule is `lo > p95` of the weighted s null at the birth loads.
- **M2**: see finding 6.
- **D1, D2** (`verdict_dating.py:114–141, 382–395`): match §6, including D2's "at or above" and "below" branches and the D1 "contains" outcome. D2 enters cases with r_J(t_b−2) ≤ 0 as negative ratios, as the rule is written. The recount's own guard exposed this, and Result 34 reports both readings.
- **D3**: b_act is "the first valid t with r_J(t) ≥ 0.5 max over valid t", which matches §2 (`SPEC5_dating.md:25`). The §1 table (`SPEC5_dating.md:20`) says "half its final value". The frozen text defines b_act two ways.
- **Last-second edit at freeze.** In `reuse-freeze-5` the last verdict edit (`9c34bddf6`, validity from T_9 instead of T_6), the spec edit (`5e34ac57d`), the merge and the tag all share the second 14:17:33 PST. The frozen verdict's scale-gate value key still reads `min_valid_share_from_T6` (`verdict_dating.py:332`; banked in `dating/verdict_dating.json`) while the rule reads T_9. No dry-run output is banked for the frozen SHA, so the claim "after the dry run passed" cannot be checked for the tree that was tagged.

Severity: D3 wording and the stale key are **cosmetic**. The unbanked dry run **weakens the process**.

## 8. Rules with no room to fire, and gates loosened after they failed

Rule: CLAUDE.md Instruments 5 ("Check that a kill condition has room to fire before freezing it").

- **ALWAYSON B1.** The refuting branch needs C_norm < A1 − 16. §7 predicted A1 = 12, so the branch could not fire under the author's own prediction. The errata admit this (`SPEC_qwen_alwayson.md`, errata). The refuted-if ranges of A1, A2 and C_norm start at 0, so they fire only from above.
- **SPEC5 validity gate.** It starts at T_9 because the banked shares were 0.856, 0.872 and 0.926 at T_6 to T_8 and 0.955 at T_9 (`SPEC5_dating.md:43`). The start point was chosen so the gate passes on the frozen scales, so it had no room to fail there.
- **5b scale gate.** It compares the 5b T_15 medians with the frozen run's T_15 medians: the same instrument twice. It passes at exactly 0.0 (`amend5b → gates.scale.value.max_abs_diff_T15`). The comparison that had failed, against the bank, was moved to "reported".
- **5b anchor gate.** It was loosened from a per-case maximum (failed at 17 cases) to the median.

Both 5b changes are disclosed. Each replaces a gate that failed with one that cannot fail on this bank. Severity: **weakens the process**.

## 9. Failing inputs: all were run and all failed; they test only one direction

- All 16 `failing_input_*` directories exist: 4 SPEC4, 4 SPEC5 frozen, 4 SPEC5 5b, 4 ALWAYSON. Each fails its target gate.
- In SPEC4 and frozen SPEC5, three target gates had already failed on the real bank: gate L, scale and anchor. Their failing-input runs therefore show nothing new. The journal says gate L's fails "trivially".
- Each in-gate record already carries its failing-input value (`failing_input_failed: true`), so the separate runs repeat what the gate records already show.
- What the discipline never tests is a gate passing on legitimate variation, such as another card or another window. Both SPEC5 failures were gates rejecting good data, not a broken model.

One failing input caught something real. SPEC4's gate L failing input (ρ_P must read under 0.5) read 0.95. That is the most informative number of the day, and SPEC5 exists because of it. Severity: process observation. The step is cheap. It is ritual in 15 of 16 uses.

## 10. Provenance: 22 of 24 numbers resolve; four groups do not; there is no claims register

`process_trace.py` traced 24 load-bearing quotes from Results 24–37 and ALWAYSON Results 1–6 to artifact keys. 23 match exactly at printed precision. Row 14 (the T_9-on D1 intervals, quoted as seed 1) resolves only to the read's seed-2 values.

Quotes with no banked artifact:

- **The SPEC4 remainder.** Its interval [0.025, 0.085] (seed 1), the read's [0.022, 0.077], and "40 to 53% of draws fall under the 0.05 line" appear in RESULTS.md:94, REVIEW_birth.md:5 and :41, NOTE_high_background.md:3, NEXT.md:23 and POST_full.md. No JSON or text file under `results/birth/` holds them. The SPEC4 read report and its seed-2 recount were left in a session scratchpad. This interval is the error bar of Result 27's headline.
- **SPEC5 seed-1 mean-scale intervals.** 0.584 [0.514, 0.654], 0.637 [0.531, 0.742] and J ratio 1.18 [1.12, 1.30] (RESULTS.md:111–112, REVIEW_dating.md:21). Only the read's seed-2 values are banked (`read/READ_dating.md`, E1 row: 0.584 [0.512, 0.650], 0.637 [0.529, 0.736]). The coordinator's seed-1 code ("I verified … with my own code (seed 1)", JOURNAL.md, 19:55 CST entry) is not committed.
- **SPEC5 T_9-on restrictions.** These are quoted as seed 1, with the same gap.
- **The 15:05 CST verification script** ("27 quoted numbers") is not committed.

Other gaps:

- No claims register exists for REUSE or ALWAYSON (CLAUDE.md Provenance 2). Results are numbered but carry no status tag. Corrections overwrite the sentences, and the history lives only in git and in the errata sections.
- `verdict_birth.json` and `verdict_dating.json` record no git SHA and no run time. "Run once at commit X" is supported only by the journal and by mtimes.

Severity: **weakens a claim** for the SPEC4 remainder interval. **Weakens the process** for the rest.

## 11. Hand-written timestamps are wrong; git saves the order

Every 2026-11-02 journal heading carries a CST label 0 to 57 minutes later than the commit that added it. Examples: "15:05 CST" committed 14:29 CST; "19:55 CST" committed 19:32 CST; "16:05 CST" committed 15:46 CST. A label later than its own commit cannot have been read from a clock.

Consequences on the face of the text:

- **SPEC5 stamps.** `SPEC5_dating.md:43` says "set 2026-11-02 16:25 CST before freeze" and line 52 says "added … 16:20 CST before freeze". The freeze tag is 16:17:33 CST. Git shows the edits at 16:17:33 and 15:48 CST.
- **Amendment 5b.** Its stamp is "17:50 CST", after the 5b launch at 17:36:41 CST. Git shows the commit at 17:27 CST.
- **The journal's own correction.** It says the misplaced "15:30 CST" entry "was written at about 14:55 CST" (JOURNAL.md:2038). The commit `76ad90d0b` is 14:33 CST.

Severity: **cosmetic** for validity, because git proves the right order. It **weakens the process** as an audit trail: a reader without git would conclude that two rules were set after the freeze and that 5b was written after its run started.

## 12. Samples

- **SPEC4.** It did what §12.5 and §12.6 ask. The T_15 load was opened mid-run (JOURNAL.md, 10:40 CST entry). Highest and lowest I′ per tercile, one fresh case per tercile and one pre-birth case were opened before the verdict (13:16 CST entry; `scripts/review/birth_samples.py` committed 2 min earlier). `birth/1/t15/samples/arms.jsonl` holds the prompt, arm, set and fall beside each other. These samples are not in git: 43 of 2,752 bank files are tracked. The rest are on disk and in the verified S3 copy.
- **SPEC5, frozen run.** §9.4 asks for "five cases' curves with their prompts and marked tokens; the anchor gate's per-case equality" before any number. The journal records three cases' T_0 tokens, prompts and means (16:30 CST entry) and then the verdict (17:30 CST entry). No curve was opened, and the anchor equality was first computed by the verdict. For 5b, one pole's trajectory was read by eye.
- **ALWAYSON.** The job printed the counts in its final line before the samples were opened. The coordinator recorded this as a defect.

I opened two sample files myself:

- **`dating/1/t15/samples/prompts.jsonl`**: 972 rows (243 cases × 2 J + 2 O* contexts), keys `job, side, tok, prompt, marked_token, n_tokens`. The first row is `L04N10274+:c2`, J. Its prompt is ordinary web text (a VPN-crack page) ending in "…your security being deton", marked token " deton", 257 tokens. This matches the 256-token window and SPEC4's banked prompt for the same token. The file holds no activation value beside the prompt, so the measured quantity (a_P) is not in the sample. CLAUDE.md Instruments 6 asks for the prediction beside the prompt. Partly what the spec describes.
- **`alwayson/results/1/samples/windows.jsonl`**: one header row and 10 windows of real corpus text (an asp.net page, a half-marathon blog). Each window carries, per read block, the 5 largest-|ā| neurons with corpus ā, mean |a| and the window mean, plus the window's own top 5 with an `in_loop_set` flag. Neurons 1184 and 1047 (loop neurons) lead block 15, as Result 2 says. This is what spec §9 describes.

Severity: **weakens the process** for SPEC5. Otherwise followed.

## 13. Costs and caps

- **The 8.19 total.** It adds up: 0.524 + 0.513 + 0.696 + 0.161 + 0.787 = 2.681 before the day (`infra/aws_pg/operations/2026-11-01_reuse_specs_ab_runs.md:6`). Add SPEC4's 3.166 billed (vast operations README), 1.06 and 1.29 gives 8.197 (README.md:10).
- **Disagreements in the last digit.** RESULTS.md:115 says 8.19 and "1.28". The journal says 8.20.
- **Elapsed times.** The journal's run times (3,814 s and 4,636 s) do not match the operations record's own launch and STATUS timestamps (22:19:34Z → 23:23:26Z is 3,832 s; 23:36:40Z → 00:53:43Z is 4,623 s). This is the same watch-log error that the ALWAYSON read corrected an hour earlier (518 s → 527 s). The correction did not carry over.
- **Units.** SPEC4's hours are vast billed hours. The AWS runs are launch-to-STATUS hours.
- **The cap.** `SPEC.md:145` freezes a "hard cap 5.0 GPU-h on g6e.2xlarge", an AWS instance type. At 15:05 CST the journal said none of the queued items "starts without the user's decision on the cap" (JOURNAL.md:2022). At 16:05 CST the coordinator decided itself (JOURNAL.md:2042). It cited a comment in `infra/vast/launch_preflight.sh:6` ("AWS side is unlimited by directive"), dated August, which contradicts the study's own frozen AWS cap. The study ended 64% over its cap (8.197 of 5.0). ALWAYSON was given "its own study budget" so it would not count against the REUSE cap. Cash was small: $2.40 + $0.32 + $5.26 = $7.98.
- **Where the overrun is recorded.** It is in JOURNAL, README, RESULTS and POST_full, and in the vast operations record (0.85 h). The AWS dating operations record (`infra/aws_pg/operations/2026-11-02_reuse_dating_runs.md`) gives $5.26 but not the overrun.
- **Infrastructure in the science journal** (CLAUDE.md Process 6): offers and rent (10:12 CST), host S3 probe and download times (10:40), a whole entry on raising the watch bound (11:46), rental close and vast credit (13:45), the capacity failure `InsufficientInstanceCapacity` (16:30), and deleted reaper schedules (15:35, 19:20).

Severity: **weakens the process**. A frozen hard cap was lifted by the executor's reading of a code comment. The user should confirm whether the "autonomy directive" was meant to cover it.

## 14. Hygiene: one writer per file, named files, no secrets

- **One writer per file.** I checked the five merges (`a4031bebc`, `678a2b28e`, `040fb4b5d`, `887405986`, `57622bb1a`): 0 files were changed on both sides of any of them.
- **Commit contents.** No commit in `6410d1ef8^..HEAD` contains a log, a dmon file, an env file or a key. `dmon.log` sits untracked in `alwayson/results/1/` and `ab_primary/1/`. `ANTHROPIC_KEYS.md` holds environment-variable names only. It was copied from the main worktree, where it sat untracked (`07c440f9f`).
- **Bank tracking.** SPEC4's bank is mostly untracked (43 of 2,752 files). SPEC5's banks are fully tracked: 4,110 and 2,962 files, the first committed in one 4,090-file commit after both verdicts (`f239bde0d`).
- **Read files.** The files under `dating/read/` have staggered mtimes from 17:11 to 17:25. That suggests the read agent wrote code directly into the coordinator's worktree (CLAUDE.md Process 1: each agent that writes code gets its own worktree). The files are distinct, so there was no conflict.

Severity: **cosmetic**.

## 15. Speed against quality: concrete instances

- **ALWAYSON.** Draft (`9c0729486` 12:10 PST) to freeze (13:08 PST) took 58 minutes. The errata list six spec defects found after the run: B1 could not fire, ranges start at 0, B2 is blind to sign, a stale source line, a version pin that was never applied, and no gate on the forward's output. The worker built the instrument, job, verdict, dry run and items in about 35 minutes (12:33 to 13:07 PST).
- **SPEC5.** Draft (`1b1188714` 12:34 PST) to freeze (14:17 PST) took 1 h 43 min. In that window: a promised control was absent from the code (finding 4), b_act was defined two ways (finding 7), the window mismatch went unchecked (finding 5), and the last edits and the tag share one second.
- **SPEC5 corrections.** The read report landed at 17:25 PST and 30 corrections were committed at 17:32 PST. They included rewritten Results 32–37, a new script (`explore_jo.py`, mtime 17:28) and a new figure. The seed-1 cross-check behind them is not banked.
- **README.md:10** still says SPEC4's downloads "took 6 to 15 minutes each". The read corrected this to 3.0 to 15.5 minutes, and the change reached RESULTS, POST_full and the operations record but not the README. The 15:05 CST verification pass scanned five documents, and the README was not among them.
- **Result 37's internal contradiction** (finding 3).
- **Literature.** No literature search is recorded for SPEC5 ("is a birth an event", a training-dynamics question) or for ALWAYSON. Neither frozen text has a literature section. SPEC4 had one: 45 papers opened.

Severity: **weakens the process**. Most of these defects were caught by the read or by the errata. Those in findings 4, 6 and 10 were not.

## 16. Effort out of proportion to decisions

- **Volume.** The day produced about 47,000 words of spec, review, read, results, note and post text (wc over the 13 documents) and 8,000 words of journal. The decisions: one instrument artifact (SPEC4 Part A), one knife-edge rule (M2), one fresh-set confirmation (S1), one refutation (ALWAYSON A1) and one more instrument artifact (SPEC5).
- **Repetition.** Each headline number is restated in 5 to 8 documents. 0.207 appears in JOURNAL, NEXT, NOTE, POST, POST_full, RESULTS and REVIEW_birth. This repetition is why corrections fail to propagate (README.md:10).
- **Word counts.** Three commits were spent on POST.md's word count (`d9116d927`, `a60809299`, `9ad99ebd8`: 899, 904, 899).
- **The method note.** `NOTE_high_background.md` was written although SPEC4 §6 ties the note to "H_hub not refuted", and H_hub was refuted. Its headline interval has no artifact.

Meanwhile, three cheap checks with decision value were skipped: the registered global-scale control, the five-curve sample check, and the room checks at freeze.

What caught something:

- the different-model reads (94 items, two of them decisions);
- the builders' pre-freeze findings (gate L's original input could not fail; 502 of 3,888 scales at or below zero; the released sparse edit restored C_dir; the base hashes);
- gate L's failing input (finding 9);
- the frozen SPEC5 gates (one real mismatch, one over-tight tolerance);
- the recounts, in two small ways (SPEC4's float tie; SPEC5's negative D2 ratios).

What was ritual without a catch: 15 of 16 failing-input runs; the verbatim restatement of predictions two seconds before a scripted verdict; the coordinator's self-REVIEWs, which agreed with the drafts the read then corrected; ALWAYSON's weight-hash "known number", which checks bytes, not the forward.

Severity: **weakens the process**.

## 17. Forward risk: the next dating spec cannot confirm on these cases

NEXT.md:41, item 7, proposes rules on the J/O* two-step gain "each with its line set on the banked grid-wide distributions before the forward", using "the existing bank". The quantity has already been computed on every primary and fresh case (`dating/explore_jo.json`: 1.27 [1.15, 1.42] and 1.16 [1.04, 1.32]) and is quoted in RESULTS, REVIEW, POST_full and README. The 91 fresh cases have now been read under the frozen scales, 5b, the read's E1, E2 and X1 to X4, and J/O*.

Rule: research-spec principle 5 ("whoever tunes the pipeline never sees the confirmation half"). Severity: would make a future confirmatory claim **not count** unless the next spec uses cases never read, or states that it is exploratory.

---

## The three process changes I would make first

1. **Read first, write once.** The different-model read runs on the verdict JSON, the samples and a bare table of numbers before any RESULTS, REVIEW, POST or journal decision sentence exists. Results then go into one document with a claims register: ID, sentence, artifact key, status tag. Every other document cites IDs instead of restating numbers. This targets findings 2, 10, 15 and 16.

2. **A scripted freeze check, banked with the tag.** It has five parts:
   - (a) Every registered control and reported item in the spec maps to an output key the verdict writes. Any "not available" blocks the freeze.
   - (b) Every rule branch is evaluated under the spec's own predictions and under the null. A branch that cannot fire blocks the freeze.
   - (c) Every gate is run once on a realistic pass case (another card, another window), not only on its failing input.
   - (d) The dry-run stdout is committed with the frozen SHA, and the verdict JSON records SHA and run time.
   - (e) The load that carries the most gates runs first and is read before the rest.

   This targets findings 4, 5, 7, 8 and 9.

3. **A sealed path after a gate fails.** When a frozen gate fails, no script prints rule values: the recount honours the verdict's gate failures. Any deviation is written before its numbers. It is labelled exploratory in the spec text, the generated grid and the figure footer. It can be confirmed only on cases never read. The coordinator stops at a stated cap unless the user's own message lifting it is quoted. Times are taken from git or `date -u`, never estimated. This targets findings 3, 11, 13 and 17.
