# STAGEDIFF journal

Starts at the first launch. One entry per milestone: milestone · what changed · why · what is open.
Predictions are written before unblinding under a `PREDICTIONS` heading. Never backfilled.

## Entry 1 · spec drafted · no launches
- Worktree `../interp_research-stagediff`, branch `stagediff` from `main@9b9dbbc5`.
- Files: `SPEC.md` (draft v0.1), `PROJECT.md`, `checks/CHECKERS.md`, `CLAIMS.md`.
- Open: NEW modules; dry-runs; first wave; freeze.

## 2026-09-04 · S1/W0 · modules written, dry-runs green, seed done, W0 launched
- Seed `seed/stagediff` (i-020ef7bf45a5d8db5, m7g.medium): C3 `MolmoAct2-Pretrain@a05effca`, C5 `MolmoAct2-LIBERO@0d24a92b`,
  C6 `MolmoAct2-DROID@d8c1abd8`, P0 `Qwen/Qwen3-4B@1cfa9a72` now in `weights/hf/hub/` (DONE 2026-09-05T01:34Z);
  `matrix_repo_facts.json` refreshed from the bucket listing (22 dirs); `matrix_audit` PASS.
- NEW modules (all with `_dryrun()` on the 4-layer stub, all PASS): `infra/pg/stagediff_{models,items,lens,interv,
  stats,bank}.py`; jobs `stagediff_{battery,fit,pair,preflight}.py` (+ `_stagediff_shared.py`), each with `--dryrun`
  writing a full `out/` tree (metrics, per_item, samples, events, manifest). `jlens` @581d3986 is VENDORED
  (`infra/pg/vendor/jlens`, sha256 per file in `VENDOR.md`) instead of pip-installed in-job: no network at job time,
  no `transformers>=5.5` dependency pull inside the 4.57.1 pin venv.
- Spec amendments found while implementing (each dated in the spec's §15 amendment log): item counts (the files
  hold 93/107/55/102/98/96, not 50/54/55/52/96/50; frozen rules give B1-beh 167 strict, B1-int 538); BOS rule
  (C1..C6 with `<|im_end|>` 151645 prepended as their processors do, C0/P0 without; equal within every adjudicated
  hop); I1 control = same-norm random rotation of the head DIFFERENCE, not of the parent head; I3 alternative walks
  past same-key partners; wikitext-103 is not in the S3 dataset cache (Hub download in-job); B3 through
  `shell_text_perplexity` (no BOS on Qwen3 → first target dropped per window, recorded).
- W0 launched (fresh prefixes `results/stagediff/w0/*/1`): smoke-C0 (battery), smoke-C4 and smoke-C1 (pipeline:
  battery --smoke then fit --smoke, the MolmoAct2-on-5.9.0 and the Molmo2-on-4.57.1 class gates), preflight §9.1.
