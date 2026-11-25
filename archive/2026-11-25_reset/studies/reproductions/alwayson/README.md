# ALWAYSON: are the loop-writing neurons of a released Qwen3.5-0.8B edit always-on neurons?

Claim and source: "Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang, Khattab; MIT CSAIL, posted 2026-11-02; page text and the released logs in `sources/`) reports that an LLM editor set W_down ← W_down − 6u(uᵀW_down) on 64 columns in each of blocks 15 and 19 of Qwen3.5-0.8B and raised MATH-500 from 7.9 to 48.1 by cutting repetition; the 128 edited neurons are the loop-writing neurons.

What this program did: asked whether those 128 neurons are always-on neurons (`SPEC_qwen_alwayson.md`), then applied the same edit to the 64 always-on columns per block and measured the repetition share (`SPEC2_edit.md`). Status: closed 2026-11-03.

Found: H_on refuted, 117 of the 128 loop-writing neurons are outside their block's top 1 percent by |ā| and 11 inside against a line of 32 (`results/verdict/verdict.json` → `rules.A1`); exploratory and not separated, the edit on the always-on columns lowers the repetition share by 0.090 [0.000, 0.175] (`results/edit/exploratory_rep_fable.json` → `R_rep.A2`); the edit's frozen rules were not read (the loop flag saturated).

Record: `results/RESULTS.md`; frozen plans `SPEC_qwen_alwayson.md`, `SPEC2_edit.md`; journal `studies/reuse/JOURNAL.md`; reads `results/reads/`, `results/edit/reads/`; claims `studies/neurons/CLAIMS.md` (A-). Code, moved from `infra/` on 2026-11-04: `code/jobs/` (the two jobs and their dry runs) and `code/pg/` (the two instruments); the INSTRUMENTS E2 code imports them.

The program's page is `studies/neurons/PROGRAM.md`; names follow `studies/neurons/GLOSSARY.md`; banks are indexed in `studies/neurons/BANKS.md`. This folder was `studies/alwayson/` until 2026-11-04.
