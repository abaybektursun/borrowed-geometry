# INSTRUMENTS E2: a released loop edit used as a known answer for the attribution ranking

Claim and source: the edit of "Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang, Khattab; MIT CSAIL, posted 2026-11-02; page and logs in `../alwayson/sources/`) changes 128 down_proj columns of Qwen3.5-0.8B, chosen by the editor, and is reported to cut repetition on MATH-500; INSTRUMENTS used it as a known answer, so that columns ranked by the program's attribution should carry the edit's effect if the ranking is sound.

What this program did: INSTRUMENTS stage E2 (`studies/instruments/SPEC_instruments.md` §4; amendments 10 to 14, 30 to 32 and 39): nine arms × 300 MATH-500 problems at an 8,192-token cap with presence penalty 1.5, in three GPU manifests.

Found: the positive control, the released edit, lowers the repetition share by 0.317 [0.247, 0.383] against a line of 0.15 (`results/verdict_e2.json` → `rules.R1`), but the frozen room gate fails on its cut clause, the pilot's cut share 0.96 against at most 0.9 (`gates.room.value.cut_base`), so every rule, this one included, is cancelled and every other reading is exploratory.

Record: Results 22 to 27 of `studies/instruments/results/RESULTS.md`; claims I-I24, I-I25 and I-I31 to I-I37 in `studies/neurons/CLAIMS.md`; journal `studies/instruments/JOURNAL.md`; verdict, failing inputs, figures and reads (`results/reads/READ_e2.md`, the coordinator's recounts) in `results/`. The frozen text cites them at `studies/instruments/results/e2/`, where a README points here.

Code, moved from `infra/` on 2026-11-04: `code/jobs/instruments_e2.py` (the GPU job), `code/jobs/instruments_dryrun_e2.py` (the weight-free dry run), `code/pg/instruments_e2.py` (the instrument); they import the ALWAYSON code in `../alwayson/code/`, and no other instrument imports them. The item builder, verdict and figure scripts stay in `studies/instruments/scripts/` (`build_items_e2.py`, `verdict_e2.py`, `figures_e2.py`), the items in `studies/instruments/inputs/`, the launch manifests in `infra/aws_pg/steps/instruments_e2_m{1,2,3}.json`. Banks: S3 `results/instruments/e2/1`, `1_m2`, `1_m3` (`studies/neurons/BANKS.md`).
