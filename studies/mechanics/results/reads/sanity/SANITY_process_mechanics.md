A hole in three papers is not a (proof of read: the first eight words of the last sentence of SPEC_mechanics.md §10)

# MECHANICS screen run 1: process and consistency check (2026-11-04)

The documents agree on every frozen reading and no commit reverted errata text, but the sanity errata S-a to S-g reached RESULTS 2 to 15, CLAIMS and the figure and stopped there: the Decision, README and NEXT still carry three of the corrected sentences. Four numbers in the documents disagree with their artifacts. R5 could not hold on the banked data and is labelled four different ways. Cost is far inside both caps, and no API call followed the user's Opus order.

Scope: `SPEC_mechanics.md` in full, `results/RESULTS.md`, `results/CLAIMS.md`, `README.md`, `NEXT.md`, `JOURNAL.md`, `results/screen/1/figure_mechanics.png`, `read/READ_mechanics.md` with its JSON, `discovery/DISCOVERY_mechanics.md`, `results/sanity/SANITY_science_mechanics.md`, `verdict_mechanics.json`, the `metrics.json` gate block, `exploratory_families.json`, the reader's manifest and usage log, `infra/aws_pg/operations/2026-11-04_mechanics_screen_run.md`, `infra/operations/credits/ANTHROPIC_KEYS.md`, and the git history of `research/mechanics` at `c49dbf48b` (`git merge research/mechanics`: already up to date). Banks read with `python3 -I` by absolute path from `/Users/abaybektursun/projects/interp_research-mechanics/studies/mechanics/results/screen/1/`. Read-only; no model, download or API call. Times: commits are PST (UTC−8), the documents say CST (UTC−6), artifacts are UTC. Severity scale, as in `studies/reuse/results/sanity/SANITY_process.md`: **invalidates a claim**, **weakens a claim**, **weakens the process**, **cosmetic**.

## Findings

**1. Four numbers in the documents disagree with their artifacts.**
- Where: `SPEC_mechanics.md` line 143 and line 151 (the "After freeze 1" record); RESULTS 9 (line 21); the Decision (line 34).
- Looked at: `metrics.json → signatures.E_null`; `numpy.quantile` of `signatures.npz → E_null`; `exploratory_families.json → unexpected_x_by_layer`; `signatures.npz → R` over `families.json → families.position` in its stored order; `discovery/DISCOVERY_mechanics.md` lines 125 to 133.
- Expected: one value per quantity in every document, equal to the artifact at the printed digits.
- Found:

| quantity | document says | artifact says |
|---|---|---|
| E′ null, 99.9th percentile | spec line 143: 0.004 | 0.00662 (`metrics.json`; RESULTS 2 and erratum M-c say 0.0066). 0.004 is the 99th percentile (0.0037), as the journal's 14:05 entry says. No erratum names the record's error. |
| unexpected_x in layers 0 to 7 | spec line 151: 70 percent | 582 of 923, 63 percent. RESULTS 11 uses a different cut (88 percent in layers 0 to 13), which is right. |
| position family's top 20 with R ≥ 0.5 | RESULTS 9: "16 of its top 20" | 18 of 20 by the bank; the discovery file says 18 of 20 have R ≥ 0.79 and 16 have R ≥ 1. The same sentence's "36 percent" reproduces (108 of 300). |
| induction neurons that read repeats | Decision: "About a thousand OLMo neurons ... their strongest real passages are repeats" | No artifact gives "about a thousand". R1 counts 1,336; erratum S-d measures 52 percent of the family's R < 0.3 members at a repeat rate of 0.20 or more, on 199 of 300 opened members. |

- What this means: a reader comparing the spec record with RESULTS finds two values for the E′ line, and RESULTS 9 contradicts the discovery file it cites.
- Matters: **weakens a claim** for the Decision sentence; **cosmetic** for the other three.

**2. R5 could not hold on the banked data, and its label differs in four places.**
- Where: RESULTS 6 ("almost no room"), CLAIMS K6 ("NOT SEPARATED ... no room"), README line 7 ("not separated (no room)"), the figure's panel d ("not separated", nothing on room), spec R5 read ("almost no room").
- Looked at: `verdict_mechanics.json → rules.R5`; the frozen rule (§4 R5: interval below −0.15 holds).
- Expected: by the standard erratum M-a applied to R4, a rule whose branch cannot fire on the data is stamped so, in the same words everywhere.
- Found: the matched random share is 0.033 [0, 0.083]. To hold, the induction share's difference would need an interval entirely below −0.15, that is, a share below zero. The holding branch could not fire; only "refuted" and "not separated" could. R4 was retagged cancelled for the same kind of defect (M-a); R5 kept "not separated" with a room note that varies by document.
- What this means: H_mixed-text's reader arm was not tested. "Not separated" reads as a weak result when it is a rule with one branch missing.
- Matters: **weakens the process**. One label everywhere, for example "not separated; the holding branch had no room".

**3. The other rules had room; one gate never had a failing input.**
- Where: §3 gate table, §4 rules, freeze decision 13, `metrics.json → gates`.
- Looked at: each rule's lines against the banked nulls; `verdict_mechanics.json → counts`, `rules`.
- Found:
  - R1: the null's maximum is 0.055 against the 0.2 line, so "refuted" (fewer than 5 neurons above 0.2) was reachable; 1,336 holds. The count is set by the floor (M-c), stated in RESULTS 2.
  - R2: random heads read 0.980 and the line is 0.75, so both branches were reachable.
  - R3: the matched median is 0.02 (one context in 50), so a ratio below 1.2 was reachable.
  - R4: no room (the T line, M-h); stamped cancelled in RESULTS 5, K5, README and figure panel c. The frozen `verdict_mechanics.json` still reads "not separated" and scores the R4 prediction `in_range: true`; M-i says it cannot be scored. The frozen JSON is kept, and RESULTS cites the erratum.
  - The "unexpected" family is empty by construction (the T line), as RESULTS 11 and M-i state.
  - The scale gate has no registered failing input (§3 table: "none"; `metrics.json → gates.scale.failing_input: null`). CLAUDE.md asks every gate for one.
  - Freeze decision 13 asked for the null's own count beside every family count. RESULTS 9 gives the position count (1,077) without its null count (9), and the count above the previous-token line (2,939 neurons, null 0) appears in no Result.
- Matters: **weakens the process** (the scale gate; the missing null counts).

**4. The sanity errata S-a to S-g did not reach the Decision, README, NEXT or the journal.**
- Where: RESULTS Decision (line 34), README line 7, NEXT items 1 and the follow-up line, JOURNAL, RESULTS 12, CLAIMS K10.
- Looked at: every place the corrected sentence of each S and M erratum could appear; `git show c49dbf48b`.
- Expected: the corrected sentence wherever the old one stood (spec: "the corrections bind the Results").
- Found:
  - S-a ("window-start neurons" names only the 18): NEXT item 1 asks for "60 window-start neurons". The follow-up line "the first-positions family should be named by its decay" keeps the M-f wording that S-a replaced with late-position quieting.
  - S-b ("rare-token sequences"): the Decision and README still say "non-language-like input". The sanity file's bottom line named both places.
  - S-d (the measured share replaces "about two thirds read repeats"): the 52 percent appears in no Result and no claim. RESULTS 12 says the 199 R < 0.3 members "read repeats in text", K10 calls them "repeat readers", NEXT item 1 asks for "60 repeat-reading induction neurons (R < 0.3)", and the Decision says their strongest passages "are repeats".
  - S-f: the Decision carries it; RESULTS 6 gives only the first reason for R5's blindness (sets across clusters), not the 64-token window.
  - S-g (NEXT's seed sentence): reworded to "stable under bootstrap seeds in the read; new sequences were not drawn". The sanity finding said the count is a deterministic function of the bank and the sentence should cite the null's spread (sd 0.00125). A deterministic count cannot be stable under bootstrap seeds; the reworded sentence still cites a check that does not bear on it.
  - S-c, S-e and the M series (M-a to M-i) reached RESULTS, CLAIMS, README and the figure. Panel c now reads "cancelled, no room (erratum M-a)", regenerated at `c49dbf48b`.
  - M-i's scoring of record has no counterpart in RESULTS: runbook step 6 asks for "the grid of §5 filled one to one", and RESULTS gives predictions for R1, R2, R3, R5, Results 7 and 8 only; the head layers (landed), the unexpected count (missed, 0 by construction) and R4 (not scoreable) are absent.
  - JOURNAL ends at 14:45 CST; there is no entry for the sanity read or the S errata of 18:20 CST.
- Matters: **weakens a claim** (the Decision's two sentences and NEXT item 1, which cannot be run as written); **weakens the process** (journal, grid).

**5. Labels: the Decision and README state exploratory findings without the label; two post-hoc readings are tagged HOLDS.**
- Where: Decision; README line 7; CLAIMS K8 and K9; figure panel d.
- Looked at: the label each reading carries in RESULTS, CLAIMS, README, the figure and the spec.
- Found:
  - The Decision states the two kinds of induction neuron, the offset family ("a computation about whether the input is language at all"), token-class detectors and window-start neurons, all of them discovery patterns (Results 12 to 15, labelled exploratory), with no label. README's status says "Discovery: ..." without the word.
  - K8 (late-position quieting, the sanity read's restatement after unblinding) and K9 (the negative-excess family, found by the reader after unblinding) are tagged "HOLDS (reported)". Neither had a rule; the register's own vocabulary has EXPLORATORY.
  - Every other exploratory reading carries its label: Results 5 (without T), 9, 11 to 15; K5, K10 to K13; `exploratory_families.json` states that it was registered after unblinding.
- Matters: **weakens a claim** (the Decision); **cosmetic** (K8, K9).

**6. Several RESULTS numbers rest on scripts that were not saved.**
- Where: RESULTS status line ("Every number resolves to `verdict_mechanics.json`, the bank beside it, or the read's and the discovery's JSON files"); Results 7, 8, 9, 12, 13.
- Looked at: `read/recount_mechanics.json`, `discovery/discovery_stats.json`, `DISCOVERY_mechanics.md`, the sanity file's preamble.
- Found:
  - Results 7, 8 and 13 quote the sanity read (about 20 against about 8,700 occurrences; 0.97 and 0.29 of natural level; correlation −0.82; 18 of 300 against 1 of 300; 16 of 54 against 1 of 60; 0.42 against 0.38). The sanity file says its scripts lived in the session scratchpad and were not committed. In INSTRUMENTS, erratum E6-e withdrew the coordinator's recount numbers for exactly this reason.
  - Result 9's "36 percent" and "16 of its top 20" are labelled "coordinator's recount"; no recount file exists, and the second number is wrong (finding 1).
  - Result 12's "−0.16 [−0.24, −0.12] (coordinator's recount)" resolves to the discovery analyst's file (`DISCOVERY_mechanics.md` line 82), not to a coordinator artifact.
  - Everything else checked resolves: R1 to R5 to the verdict; 94,655, 0.721, 31 percent, 6.2 [5.2, 9.6], 1.16, 39 neurons, 0.627 to the read; 9.5 against 39, 88 percent, 4.9 against 1.7, 14 of 20 to the discovery file.
- Matters: **weakens the process**: the status line's claim is false for five Results.

**7. Costs and caps reconcile; the key register's summary row does not.**
- Where: RESULTS 1 and 6, README cost line, spec "After freeze 1" record, the operations record, `ANTHROPIC_KEYS.md` lines 18, 20 and 53.
- Looked at: the operations record's timestamps and price; `reader/explain/responses/mech-coherence.usage.jsonl` (240 rows).
- Found:
  - GPU: 650 s from instance launch (19:44:38Z) to STATUS (19:55:28Z), 0.18 h, $0.54 at $3.00424 per hour; the record also gives the upper bound to termination, 0.293 h and $0.88. RESULTS and README call the 650 s "billed"; the record calls it launch to STATUS. Either figure is under a fifth of the 1.5 GPU-h cap. No deviation was needed.
  - API: 464,616 prompt and 42,593 completion tokens at $1 and $5 per million is $0.678, written $0.68 in RESULTS 6, README, the spec, the journal and the register row. Cap $5 on key 2. No overrun.
  - The register's summary row for key 2 still reads spent $9.22, remaining $190.78, and the total line "$380.18 (2026-11-03 17:00 CST)"; with this batch it is $9.90 and about $190.10, as the register's own row 53 says.
  - The operations record says `families.json` was not committed; it was committed at `08627a7f6`, three minutes after the record.
- Matters: **cosmetic**.

**8. No API call followed the user's 14:19 CST order; one default still points at Sonnet.**
- Where: spec "Standing change" paragraph; `infra/pg/settings/`; `studies/mechanics/scripts/build_items.py`; `studies/reuse/scripts/judge_items.py`.
- Looked at: the usage log's timestamps and models; the register's rows dated 2026-11-04; `git show e1ca8aee0`.
- Found: the only API work in this study is batch `msgbatch_016QtFBDccM1WxFooAts5bRA`, submitted 20:08:35Z and collected with every result stamped 20:14:34Z to 20:14:34.68Z, all `claude-sonnet-5-5`, five minutes before the order (20:19Z). The register shows no later API row. `e1ca8aee0` (14:20 CST) made `anthropic_opus55_high.json` the default of `build_items.py`, but that file's docstring (line 25) still names the Sonnet settings file, and the REUSED `judge_items.py` (line 231) still defaults to `anthropic_sonnet55_high.json`. NEXT says every API call from here runs on Opus.
- Matters: **cosmetic** now; a successor that calls `judge_items.py` with its defaults would break the order.

**9. Hygiene.**
- Commit trailers: all 24 commits on `research/mechanics` that touch the study carry a Co-Authored-By line (Fable 5.1 for the coordinator, Opus 5.5 for subagents; the sanity commit `70403028f` carries both).
- Banned words: none in any `.md` file of the study, the operations record or the register; the two hits in `discovery/digest_*.txt` are corpus code text.
- Em-dashes in lines written on 2026-11-04 (by `git blame` author time in CST): one, a table cell in `READ_mechanics.md` line 189. The journal's headings were cleaned at `79c93cd1c`.
- Conflict markers: none.
- Stale status lines: the spec's line 3 still reads "draft, 2026-11-04 13:05 CST (19:05Z), not frozen"; RESULTS and README status lines are dated 14:45 CST and do not mention the 18:20 CST errata; README's reading list omits `results/sanity/`. The discovery file's header says "R4 not separated, R5 pending" with no banner; it is a record written before M-a.
- "Pending" for a stage that ran: the spec's "After freeze 1" heading and bullet say R5 pending, and the R5 read follows in the same section; acceptable as a record.
- Matters: **cosmetic**, except the spec status line, which **weakens the process**.

**10. No errata text was reverted.**
- Looked at: every line added by the post-unblinding record (`e88700ee4`), the M errata (`aed7680eb`), the closeout (`e58418814`), the journal cleanup (`79c93cd1c`) and the S errata (`c49dbf48b`), checked against HEAD.
- Found: every line is present at HEAD or was replaced by its later corrected version (the journal headings without dashes; RESULTS 2, 3, 7, 8, 13, 15 and the Decision; K8, K11, K13; NEXT's seed sentence). Nothing like the INSTRUMENTS commit `b3fb35205` happened here.
- Matters: none.

## Bottom line

The mechanics documents agree on every frozen reading and no errata text was reverted, but the S errata reached only RESULTS 2 to 15, CLAIMS and the figure: the Decision and README still say "non-language-like input", NEXT item 1 asks for 60 window-start neurons where S-a found 18, and the measured repeat share of S-d (52 percent) is in no result or claim. Four numbers disagree with their artifacts: the spec record's E′ 99.9th percentile (0.004 against 0.0066), its unexpected_x layer share (70 against 63 percent), Result 9's "16 of its top 20" (18 by the bank) and the Decision's "about a thousand" (no artifact). R5's holding branch could not fire on the banked random share (0.033), yet it is labelled four different ways and was not stamped as R4 was. Cost is well inside both caps (0.18 to 0.29 GPU-h of 1.5; $0.68 of $5), and no API call followed the 14:19 CST Opus order. The spec's status line still reads "draft, not frozen", the journal has no entry for the 18:20 CST errata, and the key register's summary row omits the $0.68.

## Not checked

- The science behind any number: every check above compares documents with artifacts, and recomputes only the E′ quantiles, the position family's R counts, the unexpected_x layer shares and the negative family's R ≥ 0.5 count (52, equal to RESULTS 10).
- `inputs/audit_poles.json` and the R4 join; the harvest bank (not on disk).
- The tutorial, `LIT.md` claims, `QUERIES.md` beyond its totals (36 queries, 27 full texts, equal to the journal), and the build notes beyond their stated deviations.
- AWS billing records: costs are taken from the operations record's timestamps and its quoted price, not from Cost Explorer.
- Liveness of anything: no AWS or API call was made.
