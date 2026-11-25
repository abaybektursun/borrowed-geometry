# Consolidating the clean-neuron research: the plan

Status: **draft for the user's review, 2026-11-04 19:00 CST.** Nothing in this plan has been executed. It costs no compute. It was written after the four sanity checks of 4 November (`studies/mechanics/results/sanity/`, `studies/instruments/results/sanity/`) and the inventory below. Scope: the clean-neuron line only: already-clean, unite, reuse, alwayson, instruments, mechanics, and the three short single-neuron studies (neuronoff, neuronrw, neuronshow). The robot, lineage and realized-null programs are untouched.

## 0. What has accumulated, and what it costs

Since 17 October the line has produced, by count on 4 November:

| what | count |
|---|---|
| study folders | 10 |
| markdown documents, and their words | 370 documents, about 950,000 words |
| pre-registrations, with amendments and errata appended | 18 |
| independent reads and reviews | 18 reads, 18 reviews |
| build notes | 22 |
| prediction-grid files (one per run and per failing input) | 139 |
| journals, claims registers, queues | 5, 3, 3 |
| Python: verdict, figure, item-builder, recount scripts | 26, 21, 18, 27 (about 40,000 lines in all) |
| job modules; library modules for the line (of 232 in `infra/pg`) | 49; 33 |
| local banks in study folders; committed context files | 1.3 GB; 335 MB |
| freeze tags; branches (unmerged); worktrees | 115; 19 (10); 15 |
| names in use for each central object | 3 to 5 |

The cost is not storage. It is that no single place states what the program knows, that the same number lives in six documents with nothing tying them to the artifact, and that each study re-implements the same instruments. On 3 November a fix commit silently reverted the errata in four documents at once, and two later stages were read and corrected against the reverted text for seventeen hours before anyone noticed. That is what sprawl does; the plan is built around making it impossible.

## 1. Principles

1. **One number, one home.** Every number lives in a verdict file. Prose that states a number carries a reference to it, and a checker refuses a commit when they disagree. Figures are drawn from verdicts by one command and never edited by hand.
2. **One name per object.** A glossary fixes the name; synonyms are retired with a mapping table, and live documents use only the glossary's names.
3. **One document of record per study.** The frozen plan and the results document. Everything else (build notes, interim drafts, grids per failing input, reviews of drafts) goes to an archive folder inside the study, kept for provenance and never read for the science.
4. **One library, one job shape, one verdict framework.** A study contributes what to measure and which rules to read; capture, writing, set construction, references, bootstraps, gates, exit codes, readers and figures come from the library.
5. **Finished work is merged or archived, and worktrees die on merge.**
6. **A frozen verdict stays reproducible by its tag.** Refactoring never rewrites a past verdict; the scripts that produced it stay reachable at the freeze tag, and the library's first gate is reproducing every committed verdict from its bank.

## 2. The target shape

Study folders stay where they are (tags, reads and the tutorial cite their paths). Three program-level files are added and each study folder is cut to the same six entries.

```
studies/neurons/
  PROGRAM.md        one page: the question, the chain of studies in order, the standing results with their references, the open items, the costs
  GLOSSARY.md       one name per object, the definition, the retired synonyms
  CLAIMS.md         the single claims register, rows prefixed by study (D1-, U-, R-, A-, I-, K-), status tags as now
  NEXT.md           the single queue, each item with its refuting observation and cost
  BANKS.md          every bank: S3 path, size, sha, which verdicts read it
  LITERATURE.md     the three literature files merged, one section per question
studies/<study>/
  SPEC.md           the frozen plan with its amendments; errata as one dated line each with a pointer to the read (the correction itself lives in RESULTS)
  RESULTS.md        the document of record; every number referenced to its verdict
  JOURNAL.md        append-only, as now
  results/<run>/    verdict.json, metrics.json, samples/, figures/, grid.md (one per run), reads/
  archive/          build notes, STATE files, drafts, reviews of drafts, failing-input grids, superseded write-ups (POST.md, POST_full.md)
  README.md         ten lines: what the study asked, its status, where RESULTS is
infra/neurons/      the library (section 4)
infra/aws_pg/jobs/neurons_<instrument>.py   one job per instrument, parameterized by an items file
tools/check_results.py   the number checker; tools/make_figures.py; tools/prune_worktrees.sh
```

## 3. Documents: what moves, what merges, what is deleted

- **Per-study claims and queues merge** into the program files, ids kept with a study prefix so that every citation still resolves.
- **Build notes, STATE files, drafts, failing-input grids, the reuse write-ups `POST.md` and `POST_full.md`, and the instruments scratch reviews** move to `archive/` with `git mv` (history preserved, paths cited in old documents redirected by one line at the old path's folder README).
- **Reads and reviews** move under `results/<run>/reads/`, named by stage.
- **One grid per run**: the 139 grid files become about 20; the failing-input copies are redundant with the verdict JSON, which records each failing input's exit.
- **The three literature files** become one program file with per-question sections and the query logs appended.
- **The walkthrough page** stays the public narrative and is regenerated from PROGRAM.md's standing results after each consolidation step, not before.
- **Errata change form.** Today an erratum is written into the plan, then copied by hand into RESULTS, CLAIMS, README, the journal and the figure, and the copies drift. From now on the correction is made once, in RESULTS, as a dated edit that cites the read; the plan gets a one-line pointer; CLAIMS and the figure follow from the checker and the figure command. The plan's "frozen text unchanged" rule is kept; only its appended errata sections change form.
- **Pending corrections to carry into phase 1**, from the 4 November audits (the instruments study's owner applies them): `NEXT` item 4 and claims I23 and I32 still carry withdrawn sentences; the §14 grid's E2 R3, E2 R5 and E4 R2 rows; figures `fig_e1` (panel c), `fig_e5` (panel c, withdrawn units) and `fig_e6a` not regenerated; seven numbers off their artifacts at the printed digits (E2 accuracies, the members ratio's lower end, E5's free interval and T1's lower end, "115 neurons", the GPU total, E6c's hours); Result 31's units; E5's 0.6 GPU-h without a dated deviation; no dollar figure for any instruments run; a journal entry for the regression and the repair; eleven dashed headings; the successor readers' default settings file (now Opus by the user's order of 14:19 CST).

## 4. Code: the library

What is duplicated today, with the places it lives:

| capability | current homes |
|---|---|
| capture of activations and the per-context attribution | `unite_route.capture`, `reuse_ablate.direct_A`, `instruments_adapter`, `mechanics.tap` |
| writing a value into neurons (mean, zero, median, resample; at every position or at the marked token) | `reuse_ablate.replaced`, `instruments_values`, `instruments_e5`, `mechanics.write_neuron`, `alwayson_edit.edit_columns` |
| set construction (top-50 by attribution, the outlier exclusion, random matched, members alone) | `reuse_ablate.top_m`, `reuse_birth.top_m_excluded`, `reuse_generic.members_alone`, `instruments_e4` |
| references (two-neuron pairs, split halves, permutation and shuffled-birth nulls) | `reuse_birth`, `reuse_estimators`, `driver_partition`, `mechanics` |
| the verdict framework (gates with failing inputs, three-way rules, bootstraps over neurons or pairs, exit codes, the grid) | 26 verdict scripts, each its own copy |
| figures with the null drawn on the panel | 21 scripts |
| readers through the Message Batches API, blind ids, controls, gate coh | `judge_items.py`, `judge_verdict.py`, plus an adapter per study |
| bank readers (top-50 contexts, stats, corpus windows, S3 pulls) | `reuse_lowlayer.py`, `neurons_harvest.py`, `mechanics_screen.py`, the harvest bank readers |

Target: `infra/neurons/` with eight modules, about 3,000 lines, each with `selfcheck()` on tiny tensors: `capture`, `attribution`, `write` (the four values, the two position modes), `sets`, `references`, `rules` (gates, three-way readings, bootstraps, exits, the grid), `readers`, `figures`, and `banks`. A study then holds `items.py` (what to measure), `rules.py` (gates and rules as data, with their failing inputs), and a verdict of about fifty lines that calls the framework. The 33 line modules in `infra/pg` and the 49 jobs shrink to the library plus one job per instrument. Modules that exist only as one-offs (`reuse_ablate2`, `unite_swap`, `instruments_e2`, `instruments_e5`, the per-study dry runs) are retired after their logic has a home; their code stays reachable at the tags that used it.

The refactor's own gate, before any new study uses the library: every committed verdict in the six studies is reproduced from its bank by the library to the printed digits, as a test that runs on the laptop from the banked arrays (no GPU). A verdict that cannot be reproduced is a finding, not a reason to skip the test.

## 5. Banks

`BANKS.md` indexes every bank with its S3 path, size, sha and the verdicts that read it. Local copies are pruned to what the committed verdicts cite; the harvest grid (every neuron's strongest passages at 16 checkpoints) and the explanation bank are named as the two resources worth releasing. From now on nothing over 50 MB is committed; contexts and generations stay on S3 with their sha in the index. The 335 MB already in history stays (no history rewrite).

## 6. Names

One name each, fixed in `GLOSSARY.md`; the second column is what the live documents say now and will stop saying.

2026-11-04, phase 0: the table now uses the plain-English names of the walkthrough page where it has one (main inputs, always-on neurons, fake two-neuron pole, two halves of one cluster, reuse score), as `GLOSSARY.md` fixes them; the always-on neurons' definition carries the correction that the members that act are a few dozen mid-layer outliers.

| the name | retired synonyms | the definition, in one sentence |
|---|---|---|
| pole | neuron sign | one neuron read at one sign of its activation |
| cluster | job, task, role, region | a group among a pole's 50 strongest passages as the clustering model split them |
| main inputs | drivers, input set, contributors, D′ | the 50 earlier-layer neurons with the largest attribution to the pole on a cluster's passages, after the outlier exclusion |
| always-on neurons | high-background set, outlier set, B_t | the top 1 percent of earlier-layer neurons by mean activation over ordinary text (the global rule; a within-layer variant is named when used); the members that act are a few dozen mid-layer outliers |
| fake two-neuron pole | two-neuron reference, planted pair, null, two-neuron null | one neuron's output plus a weighted output of an unrelated neuron, read as a pole with two clusters |
| two halves of one cluster | split-cluster reference, ceiling, same-cluster halves | one cluster split into two halves sharing no document |
| reuse score | dependence ratio, reuse ratio, I, cross over own | the pole's fall on one cluster when another cluster's main inputs are written, over the fall when its own are |
| written value | ablation value, replacement | what is written into a replaced neuron: mean, zero, median or resample |
| birth | dating | the first checkpoint where a cluster's median activation reaches the pole's 99.9th percentile and does so again at the next |
| scale | s, q999 | a pole's 99.9th percentile of absolute activation over the corpus |
| repeat excess | E, induction excess | a neuron's mean activation on the second pass of a repeated random sequence minus the first, over its scale, position-corrected |
| offset neuron | the junk-text family | a neuron whose activation on random tokens sits at a fixed sign far from zero |

The glossary also fixes the vocabulary of readings: holds, refuted, not separated, cancelled (a gate failed or a rule had no room), withdrawn (a sentence retracted after a read), exploratory (a reading whose rule or object was chosen after the data).

## 7. Process changes that stop the sprawl from returning

1. **The checker.** Numbers in RESULTS carry an inline reference (`0.294 [0.229, 0.345]` followed by a comment naming the verdict file and key); `tools/check_results.py` resolves every reference and fails on any disagreement at the printed digits. It runs as a pre-commit hook on results files and in every read.
2. **Figures by command only.** `tools/make_figures.py <study> <run>` draws every figure from the verdicts; a figure's title is the verdict's reading; a read checks that the figure's commit is newer than the verdict's.
3. **One writer, one base.** A branch that edits a results document is merged with main before the edit, and the checker runs after the merge; the 3 November regression came from a fix branch cut from a stale base.
4. **Errata once.** Section 3's form; the read files items, the owner applies them in RESULTS with the checker on, the plan gets the pointer.
5. **Worktrees.** One per task, deleted on merge; `tools/prune_worktrees.sh` lists every worktree whose branch is merged and removes it on confirmation. At rest, three or fewer.
6. **Rules with room.** A rule enters a plan with the observation that shows it could fail on the control data; a rule whose line is set without data is marked provisional and is read as cancelled if the data leave it no room (the T line, R4 and R5 of mechanics; the cut clause of E2).
7. **Costs.** Every run's operations record carries hours and dollars; the key register's summary row is updated in the same commit as the batch's row.

## 8. Order of work

Each phase is one agent session or less, no compute, done when its check passes.

- **Phase 0, freeze the present.** Merge the open branches after their owners' review (`docs/walkthrough-2026-11-02`, `research/mechanics`, `fix/instruments-results-errata`, the two sanity branches); delete the merged worktrees; write `BANKS.md`, `GLOSSARY.md` and `PROGRAM.md` from the current records. Done when PROGRAM.md states every standing result with its reference and a new reader can find the program's state from it in ten minutes.
- **Phase 1, the documents.** Per study: the archive moves, the reads under results, one grid per run, README to ten lines; merge the claims and queues; apply the pending instruments corrections of section 3; regenerate the three stale figures. Done when each study folder has the six entries of section 2 and nothing else at its top level.
- **Phase 2, the checker.** Add references to every number in the six RESULTS files; write and run `check_results.py`; fix every drift it finds (the audits found 11 today). Done when it passes on all six and runs as a hook.
- **Phase 3, the library.** Extract `infra/neurons` from the 33 modules with selfchecks; the reproduction test of section 4 on every committed verdict; retire the one-offs; the next study (mechanics NEXT item 0, the control forward) is the first written on the library. Done when the reproduction test passes and the new study's scripts are under 200 lines.
- **Phase 4, the public record.** PROGRAM.md and the walkthrough regenerated from the consolidated record; the three publications of the 4 November plan drafted from them.

Estimated effort in agent sessions: phase 0 one, phase 1 two, phase 2 one, phase 3 three to four, phase 4 one.

## 9. What this plan does not do

It does not rewrite any frozen plan, move any verdict file out of its run folder, rewrite git history, delete any read, rename any tag, or touch the robot, lineage and realized-null programs. It does not change a single number.

## 10. Definition of done

- PROGRAM.md exists and is the first thing a reader opens.
- Every number in every live RESULTS file resolves to a verdict and the checker passes.
- Every live document uses the glossary's names and no retired synonym.
- Eight library modules carry every instrument; the reproduction test passes on every committed verdict.
- Each study folder has six top-level entries; grids are one per run; claims and queue are single files.
- Worktrees at rest number three or fewer; banks are indexed; nothing over 50 MB is committed.
