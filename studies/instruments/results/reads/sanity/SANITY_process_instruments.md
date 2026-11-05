A hole in three papers is not a (proof of read: the first eight words of the last sentence of SPEC_mechanics.md §10)

# INSTRUMENTS (E0 to E6c): process and consistency check (2026-11-04)

The regression of commit `b3fb35205` is repaired and no later commit reverted E5 or E6 text. What remains is ordinary drift: corrected sentences survive in NEXT, two claims, the §14 grid and three figures; seven numbers disagree with their artifacts at the printed digits; and the GPU spend (about 18 h) has passed the 12 h cap with one stage, E5, carrying no dated deviation and no stage carrying a dollar figure.

Scope: `SPEC_instruments.md` in full, `results/RESULTS.md`, `results/CLAIMS.md`, `README.md`, `NEXT.md`, `STATE.md`, `JOURNAL.md`, the figures under `results/*/figures/` and `results/figures/`, the reads under `results/*/read/`, `results/sanity/SANITY_science_instruments.md`, the verdict JSON files, `GRID_e2.md`, `results/e2/read_fable/recount_e2_fable.txt`, `results/e6/e6a_writes.json`, the `metrics.json` blocks of E5 and E6c, `inputs/e1_items.json`, `infra/aws_pg/operations/2026-11-03_instruments_e1_e3_runs.md` (which also holds the 2026-11-04 runs), `infra/operations/credits/ANTHROPIC_KEYS.md`, and the git history of this branch at `40c0a9248`. Banks read with `python3 -I`; no model, download or API call; no AWS call. Times: commits are PST (UTC−8), the documents say CST (UTC−6), artifacts are UTC. Severity scale, as in `studies/reuse/results/sanity/SANITY_process.md`: **invalidates a claim**, **weakens a claim**, **weakens the process**, **cosmetic**. The tutorial is out of scope.

## Findings

**1. Seven numbers disagree with their artifacts at the printed digits.**
- Where: RESULTS 9, 23 to 27, 29 to 31, the E1 header (line 14), the status line (line 3); CLAIMS I11, I42, I44; the spec's E2, E5 and E6 records; README and STATE cost lines.
- Looked at: `e1/verdict_e1.json → reported.members_ratio, reported.cases_I`; `e2/verdict_e2.json → per_arm`; `GRID_e2.md`; `recount_e2_fable.txt`; `e5/verdict_e5.json → reported.t12.medians, paired`; `e6/e6a_writes.json`; `inputs/e1_items.json → primary`; the operations record and journal timestamps.
- Found:

| quantity | document says | artifact says |
|---|---|---|
| E2 accuracy, base, A, P256 | RESULTS 27 and the spec's E2 record: 0.046, 0.106, 0.146 | 14, 32 and 44 of 300: 0.047, 0.107, 0.147 in the verdict, the GRID, the recount and the sanity file |
| members-alone ratio, resample over mean | RESULTS 9 and I11: 1.06 [0.78, 1.21] | lower end 0.7746 (rounded first to 0.775 in the spec, then to 0.78); the journal's 17:05 CST entry prints 0.77 |
| E5 free cross fall | RESULTS 29: 0.074 [0.054, 0.100]; spec record [0.0535, 0.1000] | [0.0534, 0.1019]: both ends differ. READ_e5 item 19 flagged it; erratum E5-a corrected the upper end in the spec only |
| E5 T1, target layer alone, removed part | RESULTS 30 and I42: 0.031 [0.019, 0.045] | lower end 0.01849, printed 0.0185 in E5-a and rounded again to 0.019 |
| E5 T5, matched count and per set | RESULTS 31 and I44: "1.1 times and per set 2.0 times", beside "8 times ... 1.4 percent against 0.17 percent" | 1.12 and 2.0 are READ_e5 item 13's values in the per-coordinate units that E5-b withdrew; in the consistent units of the "8 times", the same statistics are 0.88 and 1.58 (`e6a_writes.json`, fig_e6a). The factor between the two unit systems is sqrt(4096/2560) = 1.26 (10.3/8.1, 1.12/0.88, 2.0/1.58). Amendment 44 and the E6 record say 1.58 "reproduce the read", whose printed number is 2.0 |
| neurons under E1's 150 cases | E1 header, the E6c pre-registration, the journal's 17:15 CST entry: 115 | 104 (`cases_I.n_neurons`; RESULTS 33 says 104). 115 is the number of poles |
| GPU hours | README and STATE: "about 12.2 h" for the original stages; E6c 0.2 h (README, STATE, journal 15:45 CST) | the listed components sum to 12.12, launch to STATUS from the record sums to 12.0; the spec's E6 record says E6c "about 0.3 h billed" (launch 20:18Z, STATUS 20:31Z: 0.22 h) |

- Also: the status line says "the reader's seed 1 moved no interval by more than 0.003", while the E2 read reproduced intervals "within 0.007" and erratum E4-a's seed 1 moves the slope interval from [1.453, 1.671] to [1.449, 1.679] (0.008). RESULTS 25 compares R_KL's KL 0.0156 (500 held-out windows) with "P64's 0.0150" (the 200 matching windows; 0.0149 on the 500) without naming the two window sets.
- What this means: a reader finds two values for each of these quantities. The T5 sentence puts statistics in two unit systems side by side.
- Matters: **weakens a claim** for Result 31 and I44 (the matched-count gap is 0.88 in the units of the sentence, not 1.1); **cosmetic** for the rest.

**2. The E2 intervals in RESULTS come from two different bootstraps.**
- Where: RESULTS 22 to 25 and the header of the E2 section ("`results/e2/verdict_e2.json`, the coordinator's recount `results/e2/read_fable/`").
- Looked at: `GRID_e2.md` (the verdict) against `recount_e2_fable.txt`.
- Found: R_E is quoted as [0.247, 0.383], the verdict's (the recount gives [0.253, 0.380], which the journal's 21:05 CST entry of 2026-11-03 quotes). Every other arm is quoted from the recount: R_D [0.243, 0.377] (verdict [0.240, 0.370]), R_A [0.173, 0.303] ([0.173, 0.300]), R_P64 [0.187, 0.320] ([0.190, 0.320]), R_P256 [0.303, 0.447] ([0.307, 0.450]), R_norm [0.033, 0.153] ([0.033, 0.150]), R_KL [0.017, 0.140] ([0.017, 0.147]). The status line says every number resolves to a verdict file named beside it.
- What this means: the differences are bootstrap noise and change no reading, but one list mixes two artifacts without saying which number came from which.
- Matters: **cosmetic**.

**3. Rules without room: all but two are labelled; the labels in the grid and in Result 18 and 28 lag their errata.**
- Where: the frozen rules of §3 to §6, amendments 39, 40, 43, 44; the §14 grid; RESULTS 15, 18, 19, 22, 28.
- Looked at: each rule's lines against the banked controls, and every erratum that names a branch or gate that could not fire.
- Found:
  - Labelled correctly: E0's R0 (cancelled by its gate); E2's R1 to R6 under the frozen room gate, whose cut clause could not be met (cancelled); E6a (cancelled, no power); the E3 detector's silhouette clause (Result 15, "has no room").
  - E2's R5 under amendment 39 has no "holds" branch (erratum E2-e: H_dose is refuted on either monotonicity failure), yet the §14 grid row reads "holds (am. 39)". CLAIMS I33 is right.
  - E2's R4 "direction suffices" branch fires about a third of the time at an exact tie (E2-j); Result 23 does not say so.
  - E1b's R5 on Qwen3-4B-Base: 35 of 56 pairs have identical sets with and without the exclusion, so only an Olmo-sized term in the top tercile could have crossed the floor (E1b-f). Result 19 states gemma's interval caveat but not Qwen's limited room; I23 states neither.
  - Gates whose room problem sits in an erratum while the Result says "every gate passes": Result 18 (E1b's high-background gate would fail on Olmo itself, 0.387; the random-matched substitute failing input can only fail, E1b-f); Result 28 (E5's held identity passes by construction and the non-finite gate had almost no room, E5-e); E6c's room gate fires only for an inert write (E6-g).
  - Both branches were reachable for E1 R1 (room gate G(mean) 0.096 ≥ 0.05), R2, E3 R1 and R2, E3r R3, E5 T1, T2 and T4, and E6c.
- Matters: **weakens the process**.

**4. Labels: exploratory readings lose their label in the grid, the summary figure, one Decision and NEXT.**
- Where: §14 grid (spec lines 686 to 697); `fig_summary.png`; Decision for Q3 (RESULTS line 39); NEXT item 4; CLAIMS I23, I24; `fig_e1_panel_d.png`.
- Found:
  - §14 grid: the E2 rows read "(am. 39)" without "exploratory" (erratum E2-a makes every E2 reading exploratory); the E4 R2 row reads "does not generalize by 0.003 (exploratory)" without E4-a's dependence on the value and the seed.
  - fig_summary: panel 3 leads with "not separated (amendment 39)" and gives the frozen "cancelled" second; the A3 panel's title has no "exploratory"; the A6 footer omits the seed flip. The figure holds nothing from E5 or E6.
  - Decision for Q3: "0.44 under Ward" without the label (Result 14 and A5 carry it).
  - NEXT item 4 quotes E2's 0.31, 0.32, 0.38 and 0.24 without the label.
  - I24 tags E2's reported recovery (72 of 128) and stability (106 of 128) HOLDS, although every E2 reading is exploratory.
  - I23 tags H_model REFUTED without E1b-f's caveat that gemma's reading is on the point while its interval contains the 0.03 floor; fig_e1_panel_d's title has the same omission.
  - The register's header lists six tags; I13 uses HYPOTHESIS, I44 REPORTED, I19 "HOLDS (instrument)".
  - Correct elsewhere: Results 2, 14, 20 to 27, A3, A4, A6; I2, I18, I26 to I28, I31 to I39, I45; README's E2 and E4 entries.
- Matters: **weakens the process** (grid, figure); **cosmetic** (tags).

**5. Errata propagation: corrected sentences that survive.**
- Where and what, by erratum:
  - E1-a, E1-b: `results/e1/figures/fig_e1.png` panel c still reads "first-order share of the fall (R4)" with the legend "members-alone arm: slope 1.04" and "pooled: slope 0.56 [0.50, 0.62], r 0.90". The figure was last committed at `94f132e72` (16:59 CST, 2026-11-03), before the errata (17:30 CST). Panel a draws no 95th percentile (E1b-g's practice number). The science sanity file reported this; it is still so.
  - E1b-b: CLAIMS I23 "Neither model has a generic term" contradicts I29 two rows below ("gemma's outlier members carry a tail term ... and a zero-value term").
  - E1b-i: NEXT item 1 says "Three differences are open" and then closes the BOS one in the same sentence.
  - E2-a: §14 grid, fig_summary, NEXT item 4 (finding 4).
  - E2-c: NEXT item 4 still asks "whether 'the weights alone name the columns' is general" and says "direction-only columns reproduce the released loop edit's repetition reduction", the reading E2-c withdrew as a weights-only finding.
  - E2-e: NEXT item 4 "256 product columns exceed it (0.38)"; the §14 grid's E2 R5 "holds".
  - E2-i: the registered 200-token margin variant of the onset split (§7) was not computed; RESULTS does not say so.
  - E2-j, E2-k: CLAIMS I32 and the §14 grid's E2 R3 row still print "R_P64 − R_D −0.053 [−0.127, +0.023]"; the frozen form is R_P64 − max(R_D, R_A), −0.053 [−0.127, +0.020] (Result 23 is right). I32 was never corrected, not reverted: `e81d2f98f` already had the old form.
  - E4-a: §14 grid E4 R2 row; fig_summary A6 footer.
  - E5-a: Result 29's interval (finding 1). `results/e5/figures/fig_e5.png` was committed at `867997a51` (13:09 CST) and not regenerated after the E5 errata (13:23 CST).
  - E5-b: fig_e5 panel c plots the withdrawn statistic (members' |ā| ||d|| s / rms(h), medians 0.896, 0.0873, 0.113); Result 31 and I44 keep two numbers in the withdrawn units (finding 1). Panel a also shows the target-layer hold at 0.046 above the all-layer hold at 0.043, while Result 30 says the target layer alone "removes as much" (0.031 against 0.025, medians of paired differences): two statistics give opposite orders and neither text names which it uses.
  - E5-e: Result 28 (finding 3).
  - E6-f: `results/e6/figures/fig_e6a.png` (committed `d4765405f`, 14:08 CST, before the E6 errata at 15:30 CST) labels the per-member statistic "the headline" and draws the per-pair ratios as if unregistered; E6-f says they were registered under the same lines and cancelled by the same gate.
  - E3-e: `fig_e3.png` (committed before the E3 errata) titles panel d "flag: silhouette and ARI(V,C) each above its null's p95" with no note that the silhouette clause had no room.
  - Reached every document: E1-c to E1-i, E1b-a, E1b-c to E1b-h, E2-b, E2-d, E2-f to E2-h, E3-a to E3-d, E3-f, E4-b to E4-d, E5-c, E5-d, E5-f, E5-g, E6-a to E6-e, E6-g; fig_e2, fig_e4, fig_e6c and fig_e1_panel_d were regenerated after their errata.
  - Not an erratum, stale: NEXT is dated 00:50 CST and was not revised after E5 and E6 (item 1's first step was run as E5 T4; the marked-token instrument of E6c is not in it). The science sanity read (`40c0a9248`, 18:21 CST) has no errata section yet and is not referenced by README, STATE or the journal.
- Matters: **weakens a claim** (I23, I32, NEXT item 4, fig_e1, fig_e5 panel c); **cosmetic** for the rest.

**6. Provenance gaps.**
- Found:
  - The accuracy values 0.046, 0.106, 0.146 have no artifact (finding 1).
  - No document and no operations row gives a dollar figure for any instruments GPU run. §9 planned about $25.
  - The operations record carries STATUS and billed time for E1, E3, E1b and manifests 1 and 2 only; manifest 3, E4, E5 and E6c have their STATUS lines only in the journal. The E5 and E6 launches were appended to the file dated 2026-11-03.
  - The science sanity file states that its scripts were not committed. Before any of its numbers enters RESULTS they need a saved script, the standard erratum E6-e applied to the coordinator's recount.
  - Everything else checked resolves: Results 14, 17, 21, 25, 30, 32, 33 to the reads; A1's exact percentiles to READ_e1b; the API dollars to the usage logs and the register.
- Matters: **weakens the process** (dollars, the operations record).

**7. Costs and caps.**
- Looked at: the operations record, the journal's STATUS lines, README, STATE, amendments 37 and 44, the E5 and E6 pre-registrations, `ANTHROPIC_KEYS.md`.
- Found:

| stage | type | hours, launch to STATUS | deviation stated |
|---|---|---|---|
| E1, E3, E1b, E2 m1, m2 | g6e.4xlarge | 0.64, 0.14, 0.43, 4.26, 3.15 | journal 18:45 CST, 2026-11-03 (projected 1.3 h over; about 0.1 to 0.2 h realized) |
| E2 m3, E4 | g6e.2xlarge | 3.12, 0.25 | same |
| E5 | g6e.xlarge | 0.56 | none: the E5 pre-registration and the 12:35 CST journal entry do not mention the cap, already exceeded |
| E6c | g6e.4xlarge | 0.22 | E6 pre-registration (13:40 CST): "The study's cap is already exceeded; the run is the coordinator's dated deviation" |
| E6b | g6e.xlarge | about 5, running | amendment 44 (4.9 GPU-h against 1.3 planned) |

  - Total about 18 GPU-h against the 12 GPU-h cap, about 1.5 times. README states the original overrun (0.2 h) and lists the follow-ups, but gives no total against the cap.
  - Dollars: unrecorded. At $3.00424 per hour (the g6e.4xlarge price the MECHANICS operations record cites) the 8.8 h on g6e.4xlarge alone come to about $27, above the plan's $25 for the whole study; 3.4 h on g6e.2xlarge and about 5.6 h on g6e.xlarge are unpriced.
  - API: $5.19 on key 2 (E0 $2.980, E0b $0.122, E3r $2.084 = $5.186), equal in RESULTS, README, STATE, the journal and the register; cap $15. The register's summary row for key 2 ($9.22 spent, $190.78 remaining, total "$380.18 (2026-11-03 17:00 CST)") was not updated for MECHANICS' $0.68 of 14:08 CST.
  - The user's order of 2026-11-04 14:19 CST (API calls on Opus only): this study's last API call was the E3r batch of 2026-11-03 16:39 CST, and the register shows only a liveness check (10:22 CST) and the MECHANICS batch (14:08 CST) on 2026-11-04, both before the order. No call broke it. NEXT items 3 and 5 plan reader batches (about $3 each) with no model named, the spec's reader uses `anthropic_sonnet55_high.json`, and `studies/reuse/scripts/judge_items.py` still defaults to it (line 231); a successor run on defaults would break the order.
- Matters: **weakens the process** (E5's missing deviation; no dollars).

**8. The `b3fb35205` regression is repaired; nothing else reverted; one record is missing.**
- Looked at: every line added by the E2/E4 errata commits `72c1b54bb` and `e81d2f98f`, by `45821b920` and `66020a6b2`, by the E1 and E1b errata (`38c1cd0fd`, `a8da994b7`), by E1b-i (`600ee8379`), by the E5 errata (`35e9510a9`), the E6 errata and follow-ups (`d572ca4d2`, `526b37fa9`, `99228ebf3`), checked against HEAD; every line `b3fb35205` removed, checked against HEAD; the diff from `99228ebf3` to HEAD.
- Found:
  - `b3fb35205` (01:04 CST, 2026-11-04) set RESULTS back to the 17:45 CST draft of 2026-11-03 (status "draft ... E2 and E1b sections are PENDING"), dropped the exploratory labels of Results 22 to 27, A3 and A4, reverted CLAIMS I27 and I31 to I35 and removed I36 to I39, reset the spec's status line, deleted the 20-line E2/E4 errata section, and deleted the 01:00 CST journal entry. Its regenerated GRID files and figures were intended.
  - `d6d6e183c` (17:49 CST) and `f613b9bc6` (17:50 CST) restored all of it. Every line the two errata commits added is at HEAD or replaced by a later intended version (the status lines; Result 23's R3 in the frozen form; I35's "(am. 39)" prefix).
  - No later commit reverted E5 or E6 text: every line added by `35e9510a9`, `d572ca4d2`, `526b37fa9` and `99228ebf3` is at HEAD. The lines missing from the E5 and E6 unblinding commits (`867997a51`, `6722a3026`) are the ones their errata replaced.
  - The reverted text stood for 16.7 hours, during which E5 and E6 were pre-registered, run, read and corrected; neither READ_e5 nor READ_e6ac noticed it.
  - Still missing: the spec's status line ends "(This line was restored on 2026-11-04 after commit b3fb35205 had reset it to "draft"; see the journal.)", but the journal has no entry about the regression or the repair.
- Matters: **weakens the process** (the missing record).

**9. Hygiene.**
- Commit trailers: every commit since 2026-11-03 12:00 PST that touches the study carries exactly one Co-Authored-By line, except the merge `d42250683` (an automatic message, 2026-11-03).
- Banned words: none in any `.md`, script or JSON file of the study, the operations record or the register.
- Em-dashes in lines written on 2026-11-04 (by `git blame` author time in CST): 11, all journal headings (lines 71, 74, 77, 80, 83, 86, 89, 92, 95, 98, 101), including the 01:00 CST heading restored by `f613b9bc6`. The MECHANICS journal removed the same dashes at `79c93cd1c`. RESULTS, CLAIMS, README, NEXT, STATE and the spec have none written that day.
- Conflict markers: none.
- Stale lines: README's figure list omits fig_e5, fig_e6a and fig_e6c, its banks list omits `e4/1`, `e5/1`, `e6b/1` and `e6c/1`, and "What was asked" omits E5 and E6; NEXT (finding 5); the journal's 14:45 CST entry precedes its 14:42 CST entry.
- "Pending": only E6b, which STATE (15:45 CST) lists as running; its liveness was not checked here.
- Matters: **cosmetic**.

## Bottom line

The `b3fb35205` regression is repaired: every E2 and E4 erratum line is back and no later commit reverted E5 or E6 text, but the journal has no entry for the regression or the repair although the spec's status line points to it, and the E5 and E6 reads worked for 16.7 hours against the reverted text without noticing. Corrected sentences survive in NEXT item 4 (256 columns exceed the edit; the weights alone name the columns), CLAIMS I23 (no generic term on either model) and I32 (the old R3 form), the §14 grid's E2 R3, E2 R5 and E4 R2 rows, and three figures not regenerated after their errata (fig_e1 panel c, fig_e5 panel c in the withdrawn units, fig_e6a). Seven numbers disagree with their artifacts at the printed digits, among them E2 accuracy 0.046 (artifact 0.047), E5's free interval [0.054, 0.100] (artifact [0.053, 0.102]), the members ratio's 0.78 (0.77), "115 neurons" (104), and Result 31's 1.1 and 2.0, which are in the withdrawn units (0.88 and 1.58 in E6a's). GPU use is about 18 h against the 12 h cap; the original overrun, E6b and E6c carry dated deviations, E5's 0.6 h does not, and no instruments run has a dollar figure. API use is $5.19 of $15 and no API call followed the 14:19 CST Opus order, though the successor readers in NEXT would default to Sonnet.

## Not checked

- The science behind any number, beyond the recounts named above (accuracy counts, the members ratio's interval, E5's medians and paired differences, the E1 cases' neuron count, the E2 intervals of the verdict against the recount).
- E6b, which is running; no liveness check was made (no AWS call).
- AWS billing records: hours are launch to STATUS from the operations record and the journal; dollars are an estimate from one quoted price.
- Figures other than fig_e1, fig_e1_panel_d, fig_e3, fig_e3_panel_c, fig_e5, fig_e6a, fig_e6c and fig_summary were not opened (fig_e0, fig_e2, fig_e4).
- The build notes beyond the amendments that cite them; `LIT.md` and `QUERIES.md`; the method note `studies/reuse/NOTE_high_background.md` (another study).
- Whether the 14 findings of the science sanity file are right; only their propagation status was checked.
