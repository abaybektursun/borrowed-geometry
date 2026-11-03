# REALIZEDNULL — handoff after S5c (session 2 unblinded; critic next; 2026-11-03 UTC)

roster 10 (S5c brief steps 1–10): done 10 · stopped 0 · failed 0 · cancelled 0 (pre-unblind checks and the one
unblind, F sample check, journal, GRID and CLAIMS, RESULT, README, figures, commit, this handoff, liveness)

**Session 2 is unblinded. The frozen tree returns `RUN-DOES-NOT-COUNT (G-SCALE)`: G-SCALE reads 4.1290 on D
against the floor of 5.** G-GEN rejects 40 of 40 RT and 40 of 40 EM_T draws, so θ_R and θ_T are not formed and §11
row 15 reads "not formed". θ_E 3.2355 [2.6546, 3.8731] and θ_M 4.2990 [3.6260, 5.2038] on F enter no label. Beside
the label, exploratory and not counted: rt/band over all 40 draws 0.3589 on F (session 1's θ_R 0.4455).
`results/q14_full_a1/verdict.json` sha256 `511e9bd8f21bb41df46c725a6097319840bc4cd2c76dd0a7f879f8c7857aac0f`. S5c is
committed in `edf6d394c`. S5c did not merge into `main`.

## Next: S5d — the critic, then the merge

1. A different model reads the artifacts before anything is believed (`result-review`, read-only), worktree root
   `/Users/abaybektursun/projects/interp_research-realizednull`, branch `science/realizednull`.
2. After its findings land: `RESULT.md` R7, `CLAIMS.md` C23–C26 and `README.md` revised as needed, figures
   regenerated, then `science/realizednull` merged into `main` (coordinator's step).

**Files the critic recomputes from** (paths under `studies/realizednull/results/q14_full_a1/` unless named):
- `sealed/window_nll_confirm.jsonl` (sha256 `435ef916…e5b4`; 210 arms × windows 98–195) and `window_nll_rd.jsonl`
  (211 arms × 0–97). From these two alone: every arm cost on D and F, θ_E, θ_M, every per-draw r, G-SCALE on D,
  G-ID1/3 on F, the window-block table.
- `verdict.json`, `registry.json` (`82dffb4d…5721`), `exploratory.json` (`af7fe8e6…75ed`), `thresholds.json`
  (`125d1c04…b380`, committed in `81c7dd57f` before the sync), `discovery.json`, `controls.json`.
- `metrics.json → job_metrics.gen_D` (G-GEN ratios) and `job_metrics.verify_C` (G-MATCH);
  `arm_stats.json → per_basis.C_w0_63.<arm>.N_T_sum` and `.w_top1` (per-unit costs and the C18a reading).
- `sealed/samples/*.json` (10 tracked; all 210 at `s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/cells/q14_full/sealed/samples/`)
  and `sealed/corpus_f.json`, against rows 98–195 of `corpus196.npy` (sha256 `ecc78704…ae63`).
- Session-1 column: `results/pg1_full_a1/verdict.json` and `closeout_2026-11-02.json`.
- Records to check against the artifacts: `JOURNAL.md` (S5c entry), `GRID.md` row 15, `CLAIMS.md` C22–C26,
  `RESULT.md` R7 and the T14/T15 row, `README.md` (Session 2, directory map).
- Code changed in S5c: `scripts/realizednull_figures.py` (`--only`, `--prefix`, F5 for G14-PRE) and one test in
  `scripts/test_realizednull_scripts.py` (11 passed). Figures `figures/q14_F2`, `q14_F3`, `q14_F5`.
- The exploratory ratios, per-unit costs, C18a reading and window blocks came from scratch scripts that were not
  committed; the S5c entry names every input key and formula, so the critic recomputes them independently.

**Points to test.** θ_E moved from 7.5844 on D to 3.2355 on F (|ln| 0.852): the S5c window-block table shows
em/band between 1.64 and 7.58 across 33-window blocks, open blocks included, with no step at window 98. The same
G-SCALE ratio on F, not a gate, reads 5.4586. The two design misses (G-SCALE floor frozen before it was computed at
14B; no 14B G-GEN calibration). F1 and F4 are not formed for session 2; F3's slope rests on 3 RT_half draws whose N
differs by 0.17%.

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
