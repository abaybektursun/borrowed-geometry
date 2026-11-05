# 11. Housekeeping after the retag, 2026-11-05

Written 2026-11-05 by an Opus worker in worktree `interp_research-clean-neurons` (branch `clean-neurons`). CPU only.
No GPU, no paid API, no S3 call, no download. Nothing committed. No worktree removed, no file deleted.

## Answer

- **Figures.** The old command `python3 -m infra.pg.neurons_figures --unblind bank/w5 --out <dir>` writes all six
  figures again (exit 0). Its F4 now comes from `draw()` in `studies/already-clean/runbook/f4_births.py`, with the
  chance level. That F4 equals the committed `studies/already-clean/results/figures/F4_births.svg` byte for byte
  (sha256 `dfc7b713ff5d94eb…`). F1 to F3, F5 and F6 also equal their committed files byte for byte.
- **Tests.** `infra/pg/tests/test_neurons_verdict.py`: 1 failed, 39 passed, 7 errors before; 47 passed after.
  `infra/pg/tests/test_neurons_explain.py` uses the same fixture: 23 failed, 36 passed before; 59 passed after.
- **Fixture cause.** Commit `dce6f9810` (2026-10-24, F41) made `pole_vocab` read `poles/vocab.json` per pole. Since then it
  refuses a "-" entry that is not the sign flip of the same neuron's "+" entry (`infra/pg/neurons_verdict.py:180-183`). The
  fixture (`infra/pg/tests/neurons_fixture.py`, old lines 94-97) still wrote one entry for both signs. It also listed
  "-" poles without their "+" pole. Two unit tests still expected the old layout. The fixture and the two tests are test-data
  errors from before F41. Each fix is a few lines.
- **Worktrees.** Carry 22 files: the `studies/neuronlineage/` study folder (7 files); the depthoff errata, the retime
  spec and the `depth_off` page (6); `walkthrough/VISUALS_PLAN.md` (1); and the `loop_or_answer` and `which_columns`
  pages (8). All 22 are copied into `clean-neurons` at the same paths and their sha256 verified. Drop:
  `neuronslider`'s `studies/already-clean/pages/neuron_across_training/` is an older copy of the committed walkthrough
  module (its `data.js` is identical by sha256), plus two `__pycache__/*.pyc` files.

## 1. The F4 path in `infra/pg/neurons_figures.py`

Change:
- `f4_births.py`: the body of `main()` is split. `draw(m, source, shown)` returns the SVG text and the summary
  (`height`, `b`, `chance_b`, `where`). `main()` keeps the sha256 check of the local metrics copy, calls `draw()` with
  the footer name `bank/w5/verdict/metrics.json`, writes the file and prints the same JSON as before. The asserts
  that tie the chance files to the metrics (births counts, b, pole count) are unchanged and now run on every call.
- `neurons_figures.py`: `f4(metrics, source)` loads `f4_births.py` from its path (`load_f4_births()`; the folder
  name `already-clean` cannot be imported as a package) and returns `draw(metrics, source, str(source))[0]`. The footer
  names the source path as given, as the other five figures do. The module docstring says F4 also reads three
  files under `studies/next` and refuses births or b other than the seventh run's.

Before the change (scratch directory `$T` holds `bank/w5/verdict/metrics.json`, sha256 `a95bfa57bfe65246…`, copied from
`/Users/abaybektursun/projects/interp_research_banks/neurons/w5/verdict/metrics.json`):

```
cd $T && PYTHONPATH=<worktree> python3 -m infra.pg.neurons_figures --unblind bank/w5 --out fig_before
→ exit 1, RuntimeError: F4 is drawn by studies/already-clean/runbook/f4_births.py since the 2026-11-05 retag […]
  No figure was written.
python3 -I studies/already-clean/runbook/f4_births.py --out $T/f4_script_before
→ sha256 dfc7b713ff5d94eb…, identical to the committed F4_births.svg
```

After the change:

```
cd $T && PYTHONPATH=<worktree> python3 -m infra.pg.neurons_figures --unblind bank/w5 --out fig_after
→ exit 0, six paths printed
```

| figure | bytes | sha256 (first 16) | against the committed file in `results/figures/` |
|---|---|---|---|
| F1_audit_classes.svg | 9,737 | bd0b6c9cd0b528da | equal (cmp) |
| F2_strong_rates.svg | 8,225 | 842b02c97734ded8 | equal |
| F3_grid_population.svg | 19,149 | 2f2ad32d7ccf2123 | equal |
| F4_births.svg | 14,264 | dfc7b713ff5d94eb | equal |
| F5_parent_test.svg | 5,268 | 7e5e87c69a2731ea | equal |
| F6_gallery.svg | 20,675 | 9e723868494d76b2 | equal |

- The script itself after the refactor: `python3 -I studies/already-clean/runbook/f4_births.py --out $T/f4_script_after`
  prints `{"wrote": …, "height": 646, "b": 0.47560975609756095, "chance_b": 0.5300452961672475, "where": "below",
  "sha256": "dfc7b713…"}`, identical to the committed file.
- Byte equality needs the documented form `--unblind bank/w5`, run from the folder that holds `bank/`. With an absolute
  `--unblind` path the footer prints that path, wraps onto one more line, and the SVG is 658 px high instead of 646.
  The footer lines are the only difference. The other five figures print the path in the same way.
- Failing input: the same metrics with one main birth count raised by 1 → `AssertionError: births`, exit 1, no figure
  written. F4 refuses births that are not those the chance level was computed on.

## 2. Tests

Command (from the worktree root): `uv run --offline --no-project --with transformers --with tokenizers --with numpy
--with pytest python -m pytest <file> -q`.

| file | before any change | after every change |
|---|---|---|
| `test_neurons_verdict.py` | 1 failed, 39 passed, 7 errors | 47 passed |
| `test_neurons_explain.py` | 23 failed, 36 passed (22 `KeyError: 'L00N1+'`, 1 sign-flip `ValueError`) | 59 passed |

Steps between, for `test_neurons_verdict.py`: the fixture fix alone gives 3 failed, 44 passed (the unit test of fix 3
and the two figure tests). Adding fix 3 gives 2 failed, 45 passed: the two figure tests stop at the refusing f4. The F4
change and the two updated figure tests give 47 passed. For `test_neurons_explain.py`: the fixture fix alone gives
1 failed, 58 passed, and fix 4 gives 59 passed.

The "before" counts for `test_neurons_explain.py` come from a `git archive HEAD infra` copy in the scratch directory.
That copy also gives 1 failed, 39 passed, 7 errors for the verdict file, the same as the worktree.

Cause and fixes:
1. `neurons_fixture.build_harvest` wrote `vocab.json` with the same entry for "+" and "-". After F41, `pole_vocab`
   checks a "-" entry against its "+" entry (`neurons_verdict.py:183`). Fix: the fixture writes the "-" entry as the
   flip of the "+" entry, as `neurons_harvest.vocab_table` does (sign -1 for the "-" pole, line 450).
2. After fix 1, `pole_vocab` stopped with `KeyError` on "-" poles whose "+" pole is not listed (`POLES` in
   `test_neurons_verdict.py:744` holds `L00N2-` without `L00N2+`). It reads the "+" entry at `neurons_verdict.py:181`. The
   real files hold both poles of every sampled neuron (JOURNAL 2026-10-25 F41: "checked on all 320 O7 neurons"). Fix:
   the fixture writes both poles of every listed neuron. `poles.json` is unchanged.
3. `test_pole_vocab_flips_the_negative_pole_and_the_suppressor_flag_follows` gave the same entry to both signs and
   expected the function to flip it. It now gives the flipped "-" entry and expects the file's own entry back. It also
   checks that an unflipped "-" entry is refused.
4. `test_negative_pole_shows_the_neurons_vocabulary_swapped` (`test_neurons_explain.py`) compared the "-" prompt with
   the "-" entry swapped. It now compares it with the "+" entry swapped (one line, docstring updated).

The two figure tests:
- `test_figures_render_to_scale_from_metrics_alone`: the new F4 exists only for the seventh unblind run, so the test
  draws from that run's `metrics.json`. It reads the local bank copy named by `f4_births.METRICS`, copied into
  `tmp_path/bank/w5/verdict/`, with `monkeypatch.chdir(tmp_path)`. It keeps the old checks: six well-formed SVGs, the
  source in every footer, bars to scale in F1, F2, F4 and F5, the F1 and F5 titles from the metrics, F6's poles from
  `q2.gallery`, and `FileExistsError` on a second build. It adds: F4 holds "chance level: random same-size groups" and
  "so b is below chance", and F4 equals the committed `F4_births.svg` byte for byte.
- `test_figures_refuse_missing_inputs_and_write_nothing`: the `q2.gallery` case now starts from the seventh run's
  metrics, so F1 to F5 draw and F6 refuses on `q2.gallery`. The other two cases still use the synthetic bank. They stop
  at F3, before F4. One case is added: the synthetic bank as it is → `AssertionError: births`, and no folder is
  written.
- Failing input for the first test: `draw()` patched to write "above chance" in place of "below chance" → the test
  fails at the F4 text assertion (scratch script `broken_f4_check.py`).
- Dependence: both tests now read `/Users/abaybektursun/projects/interp_research_banks/neurons/w5/verdict/metrics.json`,
  the file `f4_births.py` already requires. Without that file they stop with `FileNotFoundError`.

## 3. `write_registry.py` and `acceptance_check.py`

Changes:
- `runbook/write_registry.py`: the figure loop takes an inputs cell per row. F4's row now has the content, keys,
  inputs and kind of the committed `results/REGISTRY.md` row 12. Its inputs are metrics.json plus `05_chance.json`,
  `04_b.json` and `s03_histogram_tv.json` with their sha256, hashed from this repo. b's interval is read from
  `04_b.json`. The diff below showed that the b row (committed line 27) also lacked its retag mark. The script now writes
  that mark, with the chance level read from `05_chance.json` → `summary.R1t`. The docstring names the three files.
- `results/REGISTRY.md` row 12: "which now refuses and names that script" → "which since the housekeeping of
  2026-11-05 calls that script's draw()". The script writes the same words.
- `runbook/acceptance_check.py` line 97: F4's check now looks for "chance level (black line on each bar)", and the
  evidence text reads "F4 chance level of random same-size groups (runbook/f4_births.py, 2026-11-05 retag)".
  At HEAD the check looked for the opening words of the old F4 caption.

`write_registry.py` runs (it takes the explain worktree root; no explain worktree is on this laptop, so a scratch
root `E` holds the local bank copies of `bank/w5/verdict/metrics.json` and `bank/w4/o7_s_v2/explain/{judgments,
clusters}.jsonl`):

```
python3 -I studies/already-clean/runbook/write_registry.py $T/E
→ exit 1, FileNotFoundError: …/bank/w4/o7_s_v2/explain/positions.npz
```

`positions.npz` and the G2 input `bank/w4/o7_t0_g2/explain/explanations.jsonl` are not on this laptop. With empty
placeholder files for those two (scratch root `E2`):

```
python3 -I studies/already-clean/runbook/write_registry.py $T/E2
→ REGISTRY.md: 37 lines (exit 0)
diff E2/bank/w5/REGISTRY.md studies/already-clean/results/REGISTRY.md → lines 3 and 26-34 differ
```

With the two placeholder hashes (`e3b0c44298fc1c14`, the sha256 of an empty file) replaced by the committed ones
(`965c88e55ad5f2d9`, `26fae1b3fbec1ad8`), only line 3 differs. Its git fields are empty because `E2` is not a git
checkout. The HEAD script in the same setup differs at lines 3, 12 (F4) and 27 (b).

`acceptance_check.py` runs:
- The full script needs an explain worktree, a harvest worktree and an S3 listing. Run under a wrapper whose `s3ls`
  returns an empty list (no S3 call), on scratch roots holding the local bank copies, the six SVGs from §1, the
  committed pdf/ and png/, `REGISTRY.md` and `RESULTS.md`. It writes 4 PASS rows (Q1 samples for Q4B, G4 and O7, and Q2
  samples). It then stops at line 64: `FileNotFoundError: …/bank/w5/verdict/grid.md`. Further on it would also need
  the harvest manifest `bank/neurons/w3/grid/1/out/t15_step1413814/manifest.json`, which the local bank lacks. It would
  also need `handoff/S6.md`, `checks/` and `INDEX.md` in the study folder, which moved to `archive/` on 2026-11-04.
- The "§10 figures" block alone, copied verbatim from the file and run on the same figure folder (scratch
  `ac_figblock.py`):

| script | F4 file | verdict | F4 evidence |
|---|---|---|---|
| after the change | new F4 (from the old command) | PASS | "F4 chance level of random same-size groups (…) True" |
| after the change | pre-retag F4 (`git show f441f00f2^:…/F4_births.svg`) | SUBSTANCE | "… False" |
| HEAD | new F4 | SUBSTANCE | "F4 §6.4 band False" |

## 4. The rest of the list "Left for their owners" in `10_RETAG.md`

- "re-harvests cluster b" was already reverted in commit `e2e7b03c3`. `results/RESULTS.md:142` reads "re-harvests the W3
  harvest job b". No change.
- §5 line numbers: the two rows for `runbook/results_hand_edits.py` now give 44, 58 (old sentences; marks at 47, 59),
  27 (comment), 31, 38, 90, 91 (Retag section and grid label), and `runbook/f4_births.py:66` (caption).
- Each bullet of the list now ends with a dated "Done" pointer to this file.

## 5. Worktree inventory

All five branches are merged into `clean-neurons` (`git branch --merged clean-neurons`). Each worktree's tracked
files are clean; `git status --porcelain` shows only untracked entries. "In clean-neurons" was checked three ways: by
path, by sha256 against every file of the `clean-neurons` working tree of the same size, and by git blob or LFS oid on
every local branch.

| worktree (branch, HEAD) | untracked content | files, bytes | what it is | in clean-neurons | verdict |
|---|---|---|---|---|---|
| `interp_research-neuronslider` (`neuronslider`, a36a23e5e) | `studies/already-clean/pages/neuron_across_training/` | 4, 2,710,705 | Earlier prototype of the "one neuron across training" page. | Not by path. `data.js` identical by sha256 (`c6c81ef1e7b9ab08`) to `studies/already-clean/walkthrough/neuron_across_training/data.js`, whose README records it. `README.md`, `extract.py` and `index.html` are older versions; `extract.py` reads the old explain and harvest worktrees. | drop (superseded) |
| `interp_research-loopanswer` (`loopanswer`, a36a23e5e) | `studies/instruments/pages/loop_or_answer/` | 4, 3,907,306 | Prototype page: Qwen3.5-0.8B answers to 300 MATH-500 problems under nine E2 arms, with the onset of repetition. | No: not by path, sha256, blob or LFS oid on any local branch. | carry (copied) |
| `interp_research-whichcols` (`whichcols`, a36a23e5e) | `studies/instruments/pages/which_columns/` | 4, 194,863 | Prototype page: which `down_proj` columns of blocks 15 and 19 the E2 arms edit. | No. | carry (copied) |
| `interp_research-walkthrough-slider` (`walkthrough-slider`, 0ae65bc2b) | `studies/already-clean/walkthrough/VISUALS_PLAN.md` | 1, 15,659 | Plan for the walkthrough pictures (4 Nov). Committed files cite it as `../VISUALS_PLAN.md` (`walkthrough/births/README.md:3`, `explanation_test/README.md:3`, both `INSERT.md`, `births/extract.py`). | No. | carry (copied) |
| same | `studies/depthoff/ERRATA_2026-11-04.md`, `SPEC_retime.md` | 2, 61,718 | Four corrections to the DEPTHOFF record; a draft pre-registration that times one `predict_action` call with depth on and off. | No. | carry (copied) |
| same | `studies/depthoff/pages/depth_off/` | 4, 58,737 | Prototype page: 194 of 200 against 195 of 200, call time 2.16 s against 0.98 s. The errata cite it as a source. | No. | carry (copied) |
| same | `…/walkthrough/neuron_across_training/__pycache__/extract.cpython-314.pyc` (git-ignored) | 1, 19,304 | Python bytecode cache. | — | drop |
| `interp_research-neuronlineage` (`research/neuronlineage`, a36a23e5e) | `studies/neuronlineage/` | 7, 285,389 | Study folder: SPEC DRAFT v1.2 (not frozen), already-done audit, literature record, three reviews. 13 jobs, 0 run. | No. `studies/neurons/PROGRAM.md:72` names the branch as already inside `main`; the files were never committed. | carry (copied) |
| same | `infra/pg/__pycache__/read_from_passage.cpython-314.pyc` (git-ignored) | 1, 21,027 | Python bytecode cache. | — | drop |

Copies made (source worktree → the same path under `clean-neurons`; every destination was absent, `cp -p`, sha256 equal
after the copy):

| from | path | bytes | sha256 (first 16) |
|---|---|---|---|
| neuronlineage | `studies/neuronlineage/AUDIT_2026-11-04.md` | 94,225 | e9adafaccc7ddf6e |
| neuronlineage | `studies/neuronlineage/LITERATURE_2026-11-04.md` | 39,241 | 4244ddd09a3e3cb2 |
| neuronlineage | `studies/neuronlineage/README.md` | 651 | 898b96a19efc639c |
| neuronlineage | `studies/neuronlineage/SPEC.md` | 68,159 | f3e33012c2c192d0 |
| neuronlineage | `studies/neuronlineage/review_2026-11-04_critic_v1.md` | 33,813 | 593f846347554ed8 |
| neuronlineage | `studies/neuronlineage/review_2026-11-04_critic_v1_1.md` | 25,229 | 70dfc9c106979e30 |
| neuronlineage | `studies/neuronlineage/review_2026-11-04_verify_v1.md` | 24,071 | 5364ed61942c655a |
| walkthrough-slider | `studies/already-clean/walkthrough/VISUALS_PLAN.md` | 15,659 | 6e1680f6acfcf721 |
| walkthrough-slider | `studies/depthoff/ERRATA_2026-11-04.md` | 12,008 | 43f5cf9046e08def |
| walkthrough-slider | `studies/depthoff/SPEC_retime.md` | 49,710 | 115b56ec35a24c57 |
| walkthrough-slider | `studies/depthoff/pages/depth_off/README.md` | 5,237 | 03d071fbcce6ac5a |
| walkthrough-slider | `studies/depthoff/pages/depth_off/data.js` | 11,973 | eb02f9cb03428417 |
| walkthrough-slider | `studies/depthoff/pages/depth_off/extract.py` | 9,865 | 173f5039daac22d1 |
| walkthrough-slider | `studies/depthoff/pages/depth_off/index.html` | 31,662 | 89009467a4798b0e |
| loopanswer | `studies/instruments/pages/loop_or_answer/README.md` | 6,077 | db7d9cd166a49de6 |
| loopanswer | `studies/instruments/pages/loop_or_answer/data.js` | 3,858,298 | 38d96e0a23e5942a |
| loopanswer | `studies/instruments/pages/loop_or_answer/extract.py` | 11,181 | f95def3dbbbc4282 |
| loopanswer | `studies/instruments/pages/loop_or_answer/index.html` | 31,750 | f96b97ba95cb94dd |
| whichcols | `studies/instruments/pages/which_columns/README.md` | 4,457 | e5b7fef510f98fca |
| whichcols | `studies/instruments/pages/which_columns/data.js` | 151,088 | eb1b7e7b9c2da9e3 |
| whichcols | `studies/instruments/pages/which_columns/extract.py` | 7,218 | 363fe3bbb8139cde |
| whichcols | `studies/instruments/pages/which_columns/index.html` | 32,100 | f75855c7e4ef371a |

Notes on the copies:
- The task named pages as leftovers when they exist elsewhere. The three instrument and depthoff pages exist nowhere
  else in git or in `clean-neurons`, so they are carried.
- `studies/depthoff/` in `clean-neurons` now holds only these six files. The study itself is on branch `depthoff`
  (tag `depthoff-closed`, 93a22b186), which is merged into neither `main` nor `clean-neurons`. The errata say they
  apply "when branch `depthoff` is merged". Whether they are committed here or on `depthoff` is for the committer to decide.
- The copied `extract.py` files keep their old input paths. `which_columns/extract.py` reads
  `studies/instruments/results/e2/…`, which moved on 2026-11-04 to `studies/reproductions/instruments_e2/results/`.
  `loop_or_answer/extract.py` defaults to the main worktree's `studies/instruments/results/e2`, whose `generations/`
  files are untracked there. Neither was run. The copied `data.js` files are the only built copies.
- `studies/neuronlineage/README.md` still names its worktree `../interp_research-neuronlineage`. It is copied verbatim.

## 6. Files changed (none committed)

Edited:
- `infra/pg/neurons_figures.py`
- `infra/pg/tests/neurons_fixture.py`
- `infra/pg/tests/test_neurons_verdict.py`
- `infra/pg/tests/test_neurons_explain.py`
- `studies/already-clean/runbook/f4_births.py`
- `studies/already-clean/runbook/write_registry.py`
- `studies/already-clean/runbook/acceptance_check.py`
- `studies/already-clean/results/REGISTRY.md` (row 12, one phrase)
- `studies/next/10_RETAG.md` (§5, two rows; "Left for their owners", four "Done" pointers)
- `studies/next/11_HOUSEKEEPING.md` (this file, new)

Copied (new, untracked): the 22 files in §5.

Already modified in this worktree before this work, not touched here: `infra/aws_pg/jobs/next_pilot0_loss.py`,
`studies/next/JOURNAL.md`, `studies/next/pilot0/loss_check.py`, `studies/next/pilot0/reconstruct_batch.py`.

## 7. Not done, and why

1. `acceptance_check.py` and `write_registry.py` were not run end to end. The explain worktree's `bank/` (`grid.md`,
   `positions.npz`, the G2 input), the harvest manifests and the S3 listing are not on this laptop or cost money.
   `acceptance_check.py` also reads `handoff/S6.md`, `checks/` and `INDEX.md` at the study root, which moved to
   `archive/` on 2026-11-04. That is a stale-path defect for its owner.
2. The S3 copies (`s3://pg-lineage-769063704696/results/neurons/w5/`) still hold the old F4 (`10_RETAG.md` §6 item 3).
3. `pole_vocab` stops with `KeyError` on a "-" pole whose "+" pole is not in `vocab.json` (`neurons_verdict.py:181`). The
   real files hold both poles, so it does not fire on them. A harvest of single poles would stop there. The error is
   loud, so nothing is hidden; the code was not changed.
4. `10_RETAG.md` §6 item 2 and the Follow-ups item 2 still say f4 refuses. They are dated records of that state and
   were left as written.
