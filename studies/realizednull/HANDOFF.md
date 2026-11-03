# REALIZEDNULL — handoff after S5d (study closed on both sessions; 2026-11-03 UTC)

roster 10 (S5d brief steps 1–10): S5d is done. On this branch done 9 · stopped 0 · failed 0 · cancelled 0
(recomputation, gate-failure demonstrations, D-versus-F windows, sample check, dated corrections and figures, critic
report, journal and commit, this handoff, liveness below). Step 9, the merge of `science/realizednull` into `main`, is
the final step; it is recorded in `main`'s history as the merge commit, not in this file.

**The study is closed on both sessions.** Session 1 (PaliGemma-3B, run R2): `BEYOND-COSTLIER`, note `LOW-POWER`,
reviewed by its critic (`critic_result_review_2026-11-02.md`). Session 2 (Qwen2.5-14B, `results/q14_full_a1/`):
`RUN-DOES-NOT-COUNT (G-SCALE)`, G-SCALE 4.1290 on D against the floor of 5. The S5d critic
(`critic_session2_2026-11-03.md`) recomputed every session-2 number from the artifacts with its own code. All 276
checks reproduce (`results/q14_critic/recompute.json`). Session 1's verdict stands alone with one family.

- **What the critic changed.** Dated corrections, appended, in README (Session 2, map note), GRID (row 15),
  RESULT (R7, Files) and CLAIMS (C22, C24, C26; new C27 and C28). Figures q14_F2, q14_F3 and q14_F5 now carry the label
  and "the run does not count" (`scripts/realizednull_figures.py → _finish`).
- **The main exploratory finding.** RT/band and EM/band depend on the window block. Over contiguous 34-window blocks
  they span 0.16–1.02 and 1.58–8.07, and D is the top RT/band block inside 0–97 (0.905). F's 0.3589 does not
  replicate session 1's θ_R 0.4455.
- **G-SCALE counterfactual.** With G-SCALE passing, the frozen tree would stop at `RT-DOES-NOT-COUNT (G-DRAWS:R)`.
- **Two design misses** (confirmed from git): G-SCALE's floor was frozen at 2026-11-02T01:37:28Z, before its first 14B
  computation at 05:31:42Z. No 14B G-GEN calibration was run.

**Nothing is running for this study.** Liveness at 2026-11-03T00:45:55Z:
- `vastai show instances --raw` → `[]`.
- `./infra/aws_pg/pg ps` and `aws ec2 describe-instances` (pending, running; profile `fuelos`, `us-east-1`) list one
  instance, `i-09f03bd168225822b` (`g6e.2xlarge`, `pg-pipeline`, launched 2026-11-02T23:36:40Z). It is the `reuse`
  study's scale pipeline, left alone.

**Successor measurement parked.** The successor (RESULT.md "Successor questions" item 1: attention-logit
perturbation, about 0.1 GPU-h) is parked by the user's decision of 2026-11-02, relayed in the S5d brief: "we can skip
it". Nothing is scheduled.

**Open: two infrastructure follow-ups**, from `infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`, S5b
section:
- Item 7: the watchdog's static-output warning reads the boundary `live_out/progress.json`, so it warns every minute
  through a long single cell.
- Item 8: `infra/vast/.preflight_pass` (`5ab61f08e`) no longer covers `HEAD:infra`. Any further rental needs
  `bash infra/vast/launch_preflight.sh` first.
- Items 1, 3, 4 and 5 of the S4c section have no fix recorded in that file either. Item 2 was handled for this
  manifest by S5a (`expected_gpu`), and item 6 is superseded by item 8.

The sections below are kept from S5c's handoff as the record of session 2 before the critic; S5c's top block and
its S5d brief (files to recompute from, points to test) are in commit `edf1e3840`.

## S5c record (superseded by the block above)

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

- **Commits on `science/realizednull`** (merged into `main` at `3af1dfab6`, not pushed): `da55dae2d` (results without F for
  `q14_full_a1` and `q14_smoke_a2`, discovery outputs, journal), `81c7dd57f` (the thresholds sha256, JOURNAL.md
  alone), `365210bb7` (operations record and spend record), `0b11850ab` (S5b handoff), `edf6d394c` (S5c: unblind
  outputs, sealed per-window file, `corpus_f.json`, 10 sealed samples, records, figures, figure script and test),
  and this handoff's commit.
- **Liveness, 2026-11-03T00:19:53Z:** `vastai show instances --raw` → `[]`. `./infra/aws_pg/pg ps` lists one
  instance, `i-09f03bd168225822b` (`g6e.2xlarge`, job `pipeline`, running 0.72 h); `aws ec2 describe-instances`
  (pending, running) prints the same id. It is the `reuse` study's scale pipeline (main's commit `998358425`), not
  this study's; S5c left it alone. No REALIZEDNULL compute runs.
- **S5c spend:** none. The unblind needed no rental.
- **Spend:** instance 58869906 $1.829 (GPU 3.714 h $1.684, storage $0.102, other $0.043); spend record 30 rows,
  $35.12 of the $42.0 ceiling; vast credit 25.1682. Session 2's vast GPU time 5.77 h of §12.1's 7.2 h.
- **Preflight stamp:** `infra/vast/.preflight_pass` reads `5ab61f08e`. Commit `365210bb7` changed `HEAD:infra`, so
  any further rental needs `bash infra/vast/launch_preflight.sh` first. The unblind needs no rental.
- **S3:** `results/mdl/mendeleev_realizednull_q14/` holds `cells/q14_smoke/` and `cells/q14_full/` (each with its
  `_done.json`), `job.log`, `job_live.log`, `_rental_complete.json`, `timings.tsv`, `live_out/` and `attempts/1/`,
  `attempts/2/` (S4c's streamer log, moved at 19:52:01Z).
- Results tracked: the top-level files and the 10 registered D sample files of `results/q14_full_a1/`; the top-level
  files and 8 smoke sample files of `results/q14_smoke_a2/`. `banks.npz` (4.19 GB) stays on S3.
- Untracked and left so: the other 200 sealed sample files under `results/q14_full_a1/sealed/samples/` (on S3),
  the other 201 D sample files under `results/q14_full_a1/samples/discovery/`, the other 38
  smoke sample files under `results/q14_smoke_a2/samples/smoke/`, session 1's 406 sample files and
  `results/pg1_full_a1/sealed/corpus_f.json`, and S4c's 30 smoke sample files under `results/q14_smoke_a1/samples/smoke/`.

## Open

- **G-GEN at 14B.** Every RT and EM_T draw matched on C = 0–63 carries 91–95% of the band's quantity on D = 64–97.
  The frozen 5% bound therefore excludes them all. No 14B G-GEN calibration (the Grams-only check that set P7 for
  PG1) was run before session 2. A 14B claim about θ_R would need that calibration and a new pre-registration.
- N6's F5 raise on a q14 `verdict.json` is closed in S5c (`edf6d394c`): F5 draws G14-PRE.
- `README.md`, `RESULT.md` and `CLAIMS.md` describe the completed session 2 (S5c); they are revised after the critic.
- Infrastructure follow-ups 1–8 are in `infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`.

## Successor study (unchanged from S4d)

`RESULT.md`, "Successor questions" item 1: does deletion cost track the change in attention logits,
Σ_{t,s}(δq_t·k_s)²/d_h per head, in place of ‖δq‖²? One forward pass over windows 0–63 recording keys for the
banked bases, about 0.1 GPU-h; the ablation costs already exist. Prediction: cost per unit of this quantity is
uniform within ×1.3 across band, EM, EM_T, spec, RT and Haar on the banked D costs. Refuted if RT's cost per unit
stays ≤ 0.6 of the others. It is exploratory (D and F have been seen) and needs a new pre-registration.
