# REALIZEDNULL — handoff after S5b (session-2 run complete, thresholds sha256 committed; unblind next; 2026-11-02 UTC)

roster 6: done 6 · stopped 0 · failed 0 · cancelled 0 (checks and stale-log move, rental, smoke, full cell and collection, discovery, thresholds commit and this handoff)

**The session-2 full cell completed and its thresholds sha256 is committed. On D, G-SCALE reads 4.1290 against the
frozen floor of 5, so the registered label is expected to be `RUN-DOES-NOT-COUNT (G-SCALE)`.** The S4d prediction
was 4.129. G-DRAWS:R and G-DRAWS:T also fail (0 of 40 counted draws each), so θ_R and θ_T are not formed. The one
unblinding is a separate executor's job; its command is below. S5b ran no unblind and read nothing under `sealed/`.

## Unblind (once; run by the separate executor)

Worktree root `/Users/abaybektursun/projects/interp_research-realizednull`, branch `science/realizednull`, HEAD at
or after `81c7dd57f`.

Checks before the command:
1. `shasum -a 256 studies/realizednull/results/q14_full_a1/thresholds.json` prints
   `125d1c0418e02d6338397fd351769757f90af292b208ace2326f337071cbb380`.
2. `git log -p --format="commit %H" -- studies/realizednull/JOURNAL.md | grep "^+sha256(studies/realizednull/results/q14_full_a1"`
   prints that value (added in commit `81c7dd57f`, 2026-11-02, `realizednull: session-2 thresholds sha256 before
   unblinding`).
3. Add no file to `studies/realizednull/results/q14_full_a1/` outside `sealed/` before the command. Unblind refuses
   if the run files differ from `discovery.json → inputs` (224 files; equal at 23:58Z).

Command:
```
aws s3 sync s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/cells/q14_full/ \
  studies/realizednull/results/q14_full_a1/ --exclude "*" --include "sealed/*" --profile fuelos --region us-east-1
python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/q14_full_a1 --phase unblind \
  --thresholds-sha256 125d1c0418e02d6338397fd351769757f90af292b208ace2326f337071cbb380
```
- `_done.json` lists 212 files under `sealed/`. No `--topup-run-dir` (R4 not due) and no `--r2-run-dir` (R3 not due).
- G-SEAL alone (`seal_check`) passed on this sha256 at 23:57Z; it opens no sealed file.
- Expected: §6.4's first line stops the tree at `RUN-DOES-NOT-COUNT` (gate G-SCALE). §11 row 15 (θ_R on O3) is
  registered as "inside [0.877, 1.140]" under H1; with 0 counted RT draws its observed cell reads "not formed".
  If the unblind prints any other label, that label is the result.
- Then the F sample check (§9.5), the verdict and the numbers into `JOURNAL.md`, as session 1's S3 entry did.

## What S5b measured (`JOURNAL.md`, S5b entries)

1. **Box speed.** Offer 57085859 (RTX A6000, Xeon w9-3475X, 36 effective cores, unverified, reliability 0.986),
   instance 58869906. `t_grid_per_layer` 10.23 s on the smoke and 10.05 s on the full cell. f = 3.21 × the laptop:
   the g6e.2xlarge row of the S5a table. The S5a prediction "about 10 s at g6e.2xlarge speed" landed.
2. **Construction.** Smoke `construct_all` 1027 s; full cell 1627 s (27.1 min), run before any arm.
3. **G14-PRE reproduces GB-3 bit for bit.** Smoke on windows 0–7 in GB-3's batches: every NLL sum equal to GB-3's.
   Full cell on windows 0–97: the registered gate passes (largest ppl rel 6.74e-4, topsigma32, against V1a's
   rows), and all 10 arms' NLL sums on all 98 windows equal GB-3's per-window file exactly. S4c's reading of its
   [4–5] miss (batch shape, not host) predicted this.
4. **Timing.** Smoke 34.3 min; full cell 3.134 h (projection 4.74 h); 41,258 window forwards at 0.207 s; arm_stats
   thread 4,336 s, hidden behind phase B.
5. **Discovery on D = 64–97.** Run gates G-ENV, G14-PRE, G-ID1/2/3 and G-POS pass. **G-SCALE 0.021975 / 0.005322 =
   4.1290, fails.** G-MATCH on C passes for every draw (0.995–1.005). **G-GEN fails on all 40 rt draws
   (0.932–0.948), all 3 rt2x and all 40 emt draws (0.914–0.933); passes on rthalf (0.969–0.971).** The bound is
   within 5%, so G-DRAWS:R and :T are 0 of 40. θ_E on D 7.584 [5.859, 10.629]; θ_M 6.391 [4.881, 9.154]; G-MDENOM
   does not fire; top-up does not fire.
6. **Exploratory only, no registered status:** over all 40 rt draws (G-GEN-excluded), c_D(rt)/c_D(band) has a
   geometric mean of 0.905 (sd of ln r 0.148). emt/band reads 7.78.
7. **Correction made in the journal.** S5b first read the smoke's G-GEN miss as an effect of its 4-window C. The full
   cell (C = 64) misses too, so that reading is wrong for 14B. P7's C = 64 was calibrated on PG1's Grams only.

## State

- **Commits on `science/realizednull`** (not merged into `main`, not pushed): `da55dae2d` (results without F for
  `q14_full_a1` and `q14_smoke_a2`, discovery outputs, journal), `81c7dd57f` (the thresholds sha256, JOURNAL.md
  alone), `365210bb7` (operations record and spend record), and this handoff's commit.
- **Liveness, 2026-11-02T23:52Z:** `vastai show instances --raw` → `[]`. No watchdog, deadline loop or poller runs.
  The lock file `/tmp/vast-watchdog-501-mendeleev.lock` names pid 68206, which has exited.
- **Spend:** instance 58869906 $1.829 (GPU 3.714 h $1.684, storage $0.102, other $0.043); spend record 30 rows,
  $35.12 of the $42.0 ceiling; vast credit 25.1682. Session 2's vast GPU time 5.77 h of §12.1's 7.2 h.
- **Preflight stamp:** `infra/vast/.preflight_pass` reads `5ab61f08e`. Commit `365210bb7` changed `HEAD:infra`, so
  any further rental needs `bash infra/vast/launch_preflight.sh` first. The unblind needs no rental.
- **S3:** `results/mdl/mendeleev_realizednull_q14/` holds `cells/q14_smoke/` and `cells/q14_full/` (each with its
  `_done.json`), `job.log`, `job_live.log`, `_rental_complete.json`, `timings.tsv`, `live_out/` and `attempts/1/`,
  `attempts/2/` (S4c's streamer log, moved at 19:52:01Z).
- Results tracked: the top-level files and the 10 registered D sample files of `results/q14_full_a1/`; the top-level
  files and 8 smoke sample files of `results/q14_smoke_a2/`. `banks.npz` (4.19 GB) stays on S3.
- Untracked and left so: the other 201 D sample files under `results/q14_full_a1/samples/discovery/`, the other 38
  smoke sample files under `results/q14_smoke_a2/samples/smoke/`, session 1's 406 sample files and
  `results/pg1_full_a1/sealed/corpus_f.json`, and S4c's 30 smoke sample files under `results/q14_smoke_a1/samples/smoke/`.

## Open

- **G-GEN at 14B.** Every RT and EM_T draw matched on C = 0–63 carries 91–95% of the band's quantity on D = 64–97.
  The frozen 5% bound therefore excludes them all. No 14B G-GEN calibration (the Grams-only check that set P7 for
  PG1) was run before session 2. A 14B claim about θ_R would need that calibration and a new pre-registration.
- N6 (`scripts/realizednull_figures.py`) F5 draws GB-1's band and raises on a q14 `verdict.json` (S4a, open).
- `README.md`, `RESULT.md` and `CLAIMS.md` still describe session 2 as stopped at the smoke. They are to be updated
  after the unblind and the critic.
- Infrastructure follow-ups 1–8 are in `infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`.

## Successor study (unchanged from S4d)

`RESULT.md`, "Successor questions" item 1: does deletion cost track the change in attention logits,
Σ_{t,s}(δq_t·k_s)²/d_h per head, in place of ‖δq‖²? One forward pass over windows 0–63 recording keys for the
banked bases, about 0.1 GPU-h; the ablation costs already exist. Prediction: cost per unit of this quantity is
uniform within ×1.3 across band, EM, EM_T, spec, RT and Haar on the banked D costs. Refuted if RT's cost per unit
stays ≤ 0.6 of the others. It is exploratory (D and F have been seen) and needs a new pre-registration.
