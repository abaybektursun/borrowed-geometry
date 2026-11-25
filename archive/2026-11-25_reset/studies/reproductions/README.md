# Reproductions: checks of other people's published claims

This folder holds replications and checks of claims other people published (posts, released edits, recipes, projects), kept apart from the program's own research, whose page is `studies/neurons/PROGRAM.md`. Each subfolder's README names the claim and its source, what this program did, what it found and where its record is.

- `evilqwen/`: the "evil qwen" two-neuron steering post on Qwen3.5-4B (X, `_lyraaaa_`, 2026-10-23), pre-registered and judged blind.
- `alwayson/`: the 128 loop-writing neurons of the "Sparks of Weight-Space Programming" edit of Qwen3.5-0.8B against the always-on neurons, then the same edit on the always-on columns (was `studies/alwayson/`).
- `instruments_e2/`: INSTRUMENTS stage E2, the same released edit used as a known answer for the attribution ranking (was `studies/instruments/results/e2/` and three modules in `infra/`).
- `neuronshow_recipes/`: NEURONSHOW's re-runs of posted recipes, the evil-qwen probes and the two-persona combination on Qwen3-8B (was in `studies/neuronshow/`).
- `field_notes/`: notes on other people's projects near this program's questions (was in `studies/unite/archive/` and `studies/neuronshow/archive/`).

Rule: a replication is credited as "agrees with" or "does not agree with" the claim it checks, never "reproduces". Frozen plans, reports and verdicts inside keep their own words.

Moved on 2026-11-04 with `git mv`, so history follows the files; every old path keeps a README naming the new one. `studies/x/` became this folder; its `realprompt/`, a side experiment of NEURONRW, is `studies/neuronrw/side_realprompt/`. Code moved from `infra/` sits in `<claim>/code/jobs/` and `<claim>/code/pg/`, runs as `python -m studies.reproductions.<claim>.code.jobs.<module>`, and ships to GPU instances in `infra/aws_pg/pg.py`'s code tarball.
