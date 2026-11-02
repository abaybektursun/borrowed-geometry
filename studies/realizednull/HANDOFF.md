# REALIZEDNULL — handoff, final (study closed 2026-11-02 UTC; 2026-11-01 local)

roster 12: run 5 · cancelled 4 · parked 3

- **Run:** R1 (smoke), R2 (decision run), A-DISC, A-UNBLIND, CRIT (the critic's result review).
- **Cancelled:** S2-R6a, S2-R6, S2-R7 and S2-A. Session 2 was not run (`RESULT.md` R7).
- **Parked:** R3c, R4c and R5c. Their frozen conditions never fired.

**Verdict:** `BEYOND-COSTLIER`, note `LOW-POWER`, on R2, as frozen. The label describes the RT null family, not the
band (`RESULT.md` R4). Read [`RESULT.md`](RESULT.md) first.

## Nothing running, nothing rented

- 2026-11-02T07:34:10Z `./infra/aws_pg/pg ps`: "no pg-lineage instances running -> $0 GPU spend".
- 07:34:16Z `./infra/aws_pg/pg audit`: 0 running, 1 orphan reaper, `pg-reap-i-008df0960e7fd78f2` (R2's terminated
  instance; it deletes itself after firing; left alone).
- No vast.ai rental, no `mendeleev-box` permission change, no copy under `results/mdl/realizednull_q14_inputs/`.

## State

- Branch `science/realizednull` (worktree `/Users/abaybektursun/projects/interp_research-realizednull`), merged into
  `main` with `--no-ff` and not pushed.
- Tags: `realizednull-freeze-v1.0` = `0f0384c8`; `realizednull-code-v1.0` → `aeb1c873` (run R1);
  `realizednull-code-v1.1` → `a8643343` (run R2).
- Hashes: `thresholds.json` `abf25fbc…98e3`; `verdict.json` `63663941…af97`; `registry.json` `eda3a87c…a82a`;
  `closeout_2026-11-02.json` `ee9bc745…7d96`.
- Untracked and left so: `infra/pg/realizednull_provenance.json`; 205 discovery and 201 sealed sample files and
  `sealed/corpus_f.json` under `results/pg1_full_a1/`. All are on S3 under
  `s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/out/`. No committed sha256 manifest of them exists
  (critic F-10, open).

## What a successor starts from

- The questions and their refuting observations: `RESULT.md`, "Successor questions". The cheapest is one forward
  pass over windows 0–63 recording keys for the banked bases, about 0.1 GPU-h, testing whether the change in
  attention logits makes cost per unit uniform across families. F = windows 98–195 is spent; a confirmatory
  reading needs fresh windows.
- The repairs to register first: `SPEC.md` §0.4, U1–U3, and `RESULT.md` successor item 4.
- Banked inputs: per-window NLL (`results/pg1_full_a1/window_nll_rd.jsonl`, `sealed/window_nll_confirm.jsonl`),
  per-arm and per-layer statistics (`arm_stats.json`), construction records with m* per layer, and the closeout
  tables (`closeout_2026-11-02.json`). The construction Grams and banks are on S3 only:
  `results/realizednull_pg1_full_a1/out/grams_c.npz` (604 MB) and `banks.npz` (671 MB).
- Code: `infra/pg/realizednull_core.py` (N1), `infra/aws_pg/jobs/realizednull_pg1.py` (N3),
  `scripts/realizednull_analyze.py` (N5), `scripts/realizednull_figures.py` (N6), `scripts/realizednull_closeout.py`;
  session-2 code N7–N9 merged and never run (`HANDOFF_q14.md`, whose "Not settled" items still apply).
- Do not re-run `--phase discovery` or `--phase unblind` on R2: the unblinding is done once.
