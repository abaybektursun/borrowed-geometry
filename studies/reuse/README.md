# REUSE — does a neuron's new job run through the old job's upstream inputs?

**Closed 2026-11-01.** An ablation test on `allenai/Olmo-3-1025-7B` checkpoints: for 150 pre-registered (pole, new job J, older job O*) items, the top-50 upstream MLP drivers of O* are mean-replaced and the fall of the pole's activation on J is read at J's birth checkpoint and at T_15, against the job's own drivers, an energy-matched random set, a foreign neuron's drivers, UNITE's planted packed poles (null) and token- and document-disjoint same-job splits (ceiling).

- Result: **H_reuse refuted at birth under the frozen rule** (median I 0.226 [0.170, 0.308] against planted 0.174 [0.117, 0.221]); the cross fall is specific but small (R2 0.084 [0.060, 0.122]); **related new jobs reuse the old job's drivers (0.382 [0.305, 0.448]) and unrelated ones do not (0.155 [0.126, 0.210])**; the rise of I over training (R3 0.098) is matched by the same-job ceiling's own rise (0.142) and is not specific. Read `results/RESULTS.md` first, then `results/REVIEW_2026-11-01.md`.
- Pre-registration: `SPEC.md` (tags `reuse-freeze-1`, `reuse-amendment-1`; sections 0–12 frozen, §13 the amendment). Journal: `JOURNAL.md`.
- Bank: `s3://pg-lineage-769063704696/results/reuse/{sniper/1,sniper/2,primary/1}/`; local `results/`. Verdict: `results/primary/verdict.json`, `GRID.md`; figures `results/primary/figures/`.
- Code: `infra/pg/reuse_ablate.py`, `infra/aws_pg/jobs/reuse_ablate.py`, `jobs/reuse_dryrun.py`, `steps/reuse_{sniper,s3,primary}.json`; `scripts/build_items.py`, `sniper_items.py`, `s3_freeze.py`, `verdict.py`, `figures.py`, `review/fable_indep.py`.
- Cost: 1.037 GPU-h (sniper 0.524, primary 0.513); Anthropic API $0.
- Credit: Muhammed Eliwat's recgen-checkpoints (Pythia-410m), the first input-side test; UNITE (`../../../interp_research-unite/studies/unite/`) for the items, references and instruments.
