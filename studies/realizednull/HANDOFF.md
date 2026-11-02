# REALIZEDNULL — handoff after S4d (study closed on session 1; session 2 stopped; 2026-11-02 UTC)

roster 10: done 9 · stopped 0 · failed 0 · cancelled 1

- **Done:** the G-SCALE prediction held in an artifact (`results/q14_gscale_prediction/`); the S4d journal entry
  with dated corrections to S4c; SPEC §0.4 amendment U4; `RESULT.md` R7, the T14/T15 row, the spend and files
  lines, and `README.md` line 8; `GRID.md` row 15; `CLAIMS.md` C22; follow-ups 5–6 in the operations record; this
  handoff; the liveness check.
- **Cancelled:** the `q14_full` relaunch, by the coordinator's decision. The costed option is below; the user
  decides.

**Outcome.** The study is closed on session 1's result: run R2, `BEYOND-COSTLIER`, note `LOW-POWER` (`RESULT.md`).
Session 2 (Qwen2.5-14B, O3) stopped at its smoke cell under §6.6 applied by analogy. No label is registered, §11
row 15 stays unfilled, and session 1's verdict stands alone with one family (§3.8's standing rule). Session 2 spent
$1.165 of vast credit.

**Coordinator's decision (S4d, verbatim).** "Session 2 is closed as stopped under §6.6 applied by analogy. No label
is registered and row 15 stays unfilled. The relaunch is not run now: the frozen G-SCALE floor would register a
completed run as not counting, the construction step needs a code change and an unmeasured runtime, and the
deciding next measurement is the successor study (one forward pass over windows 0–63 recording keys, about
0.1 GPU-h, testing whether the change in attention logits makes cost per unit realized perturbation uniform across
families). The relaunch goes to the user as a costed option, in the handoff."

## Nothing running

- 2026-11-02T11:41:21Z: `vastai show instances` → "No instances found." (`--raw` → `[]`).
  `./infra/aws_pg/pg ps` → "no pg-lineage instances running  ->  $0 GPU spend".
- EC2 (`fuelos`, us-east-1): no pending or running instance. The stopped dev box `gpu-l40s-dev`
  (`i-04ae115b46ccd1c62`) is not this study's and was not touched.
- No vast watchdog, progress poller or deadline check runs on the laptop. One leftover shell loop from an earlier
  session (pid 72616, `until ! pgrep -f "seq 1 16"; do sleep 10; done; … tail watchdog.log`) is still alive. It
  matches its own pattern, so it never exits; it reads local files only and was left alone.
- Vast credit 29.3938 (S4c reading after the destroy).

## Relaunch option for the user (not run; scope is the user's)

**Expected outcome: `RUN-DOES-NOT-COUNT (G-SCALE)`.** On GB-3's banked per-window NLL, which the run reuses (same
windows, band, Haar s0–s2 and batching), G-SCALE reads 4.129 on D = 64–97 against the frozen floor of 5
(`results/q14_gscale_prediction/gscale.json`; 4.768 on 32–97, 4.835 on 0–97). The run's two new Haar draws can only
lower it. θ_R on O3 would be computed and reported only as an exploratory number beside that label. Refuted if a
completed run reads G-SCALE ≥ 5 on D: with the other term at its banked value, that needs the Haar maximum
≤ 0.004395 or the band ≥ 0.026611 nats/token.

**Cost on the same RTX A6000 at $0.55/h, full cell only** (`JOURNAL.md`, S4d entry):

| construction | full cell | $ |
|---|---|---|
| before the arm loop, on the CPU (at least the smoke's unfinished 1.863 h) | ≥ 5.16 h | **≥ 2.84** |
| on the GPU at §12.1's 5 min (never measured) | 3.38 h | 1.86 |
| as coded, in a thread beside the arm loop (forwards at 0.72–0.773 s) | 8.26–8.87 h, forwards only | 4.54–4.88 |

The smoke runs first in the same rental. It sits inside §12.1's registered "one full re-rental" (ceiling 3 rentals,
7.2 vast GPU-h), which is unspent.

**Recipe.**
1. Measure `t_grid_per_layer` and `t_con` at d = 5120 on a full-rank Σ, offline. Neither has ever been measured.
2. Code change in N7 (`infra/vast/cells/realizednull_q14.py:983-996`; `start_thread` at `:555-563`). Either run
   `construct_all` before the arm loop, which removes the 2.9× contention and makes construction serial, or do the
   grid scan and rejection as batched fp32 products on the GPU. Only the GPU option matches §12.1's assumption, and
   it departs from N1's numpy contract (§9.2), which the amendment records.
3. A dated §0.4 amendment in the P-series form ("code decision before session-2 data; §1 and §6 unchanged"). It
   records the construction placement, `max_billed_h` raised from 4 to at least 6
   (`infra/vast/manifests/realizednull_q14.json → watch.max_billed_h`, and §9.2's N8 row), §12.1's per-forward and
   construction figures, and the smoke window change.
4. The smoke on windows 0–7, or batched as GB-3 did, so that its windows 4–7 batch as GB-3's [4–7]. Its
   construction on a 4-window Σ measures time, not reachability.
5. A new preflight stamp: `HEAD:infra` has changed since `a77ea3db9`. Move the untracked
   `infra/pg/realizednull_provenance.json` aside, run `bash infra/vast/launch_preflight.sh`, move it back; then the
   five-file test gate (command in the S4c journal entry).
6. Spend guard. `infra/vast/budget.json → program_ceiling_usd` is 36.0 and the spend record holds $33.29
   realized, so the watchdog destroys every instance once open spend passes about $2.71, below the relaunch's
   minimum of $2.84. `budget.json` says the ceiling is raised only on the user's top-up. The manifest's
   `expected_gpu` is empty, so an auto-respawn can land on a non-A6000 (operations record, follow-up 2).
7. Rent per §9.6 step 6. No RTX A6000 has passed the base filter since 2026-11-01, so the dated offer-filter
   deviation recurs. Rental 2's host (m51579, $0.553/h, 2.3 Gb/s) loaded in 6 min and ran cleanly.
8. Then G14-PRE on windows 0–97, the discovery gates on D, the thresholds sha256 commit before F, and the commands
   at the end of this file. Row 15's verdict cell would read `RUN-DOES-NOT-COUNT (G-SCALE)`.

## Successor study (the deciding next measurement)

`RESULT.md`, "Successor questions" item 1: does deletion cost track the change in attention logits,
Σ_{t,s}(δq_t·k_s)²/d_h per head, in place of ‖δq‖²? One forward pass over windows 0–63 recording keys for the
banked bases, about 0.1 GPU-h; the ablation costs already exist. Prediction: cost per unit of this quantity is
uniform within ×1.3 across band, EM, EM_T, spec, RT and Haar on the banked D costs. Refuted if RT's cost per unit
stays ≤ 0.6 of the others. It is exploratory (D and F have been seen) and needs a new pre-registration.

## What session 2 measured (`JOURNAL.md`, the S4c entries, with the S4d corrections)

1. 0.266 s per window forward uncontended against §12.1's 0.168 s; 0.773 s while the construction thread ran
   (25 arms, not 27; 2.9×). The forward count, 41,422, matched the registered ~41,300.
2. `construct_all` on the smoke's 4-window Σ (96 grid scans and 6 draws) ran 1.863 h on the CPU without returning.
   `t_con` and `t_grid_per_layer` were never written.
3. The smoke's G14-PRE on windows 0–5 missed on three high-cost arms. Windows 0–3 reproduce GB-3 bit for bit; 4–5
   differ by up to 0.012 nats/token, from the batch shape. The spec registers no smoke G14-PRE, so the miss decides
   nothing.
4. Every other smoke check passed (G-ENV, text probe `causal`, 100/100 input hashes, corpus, provenance, 48 × 5120,
   peak GPU memory 38.65 GiB, identity arms exact), and the sample check passed on 8 files.

## State

- Branch `science/realizednull`, worktree `/Users/abaybektursun/projects/interp_research-realizednull`. This
  session's commit holds the journal, `SPEC.md` (U4), `RESULT.md`, `README.md`, `GRID.md`, `CLAIMS.md`, this
  handoff, the operations record, `S4_staging.md` (S4b's staging log) and `results/q14_gscale_prediction/`
  (`gscale.py`, `gscale.json`, and the banked input `v1abl_window_nll.json`). The merge into `main` (no push)
  follows the commit.
- Untracked and left so:
  - `infra/pg/realizednull_provenance.json` (the N4 stamp);
  - session 1's 406 sample files, 205 under `results/pg1_full_a1/samples/discovery/` and 201 under
    `results/pg1_full_a1/sealed/samples/`, and `results/pg1_full_a1/sealed/corpus_f.json` (on S3 under
    `results/realizednull_pg1_full_a1/out/`);
  - the smoke's other 30 sample files under `results/q14_smoke_a1/samples/smoke/` (on S3 under
    `s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/live_out/q14_smoke/samples/smoke/`).
- S3: `results/mdl/mendeleev_realizednull_q14/` holds `code.tar.gz`, `manifest.json`, `job_live.log`, `live_out/`
  (the smoke) and `attempts/1/` (rental 1's net-probe failure). Nothing under `cells/`.

## Commands for a run that completes (unchanged from §9.4 and §9.5; none applies today)

```
# after q14_full banks (cells/q14_full/_done.json) and the box is gone:
aws s3 sync s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/cells/q14_full/ \
  studies/realizednull/results/q14_full_a1/ --exclude "sealed/*" --exclude "banks.npz" --exclude "grams_c.npz" \
  --profile fuelos --region us-east-1
aws s3 cp s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/job.log \
  studies/realizednull/results/q14_full_a1/job.log --profile fuelos --region us-east-1
python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/q14_full_a1 --phase discovery
shasum -a 256 studies/realizednull/results/q14_full_a1/thresholds.json   # into JOURNAL.md, then:
git add studies/realizednull/JOURNAL.md && git commit -m "realizednull: session-2 thresholds sha256 before unblinding"
# S5, once, after that commit:
aws s3 sync s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/cells/q14_full/ \
  studies/realizednull/results/q14_full_a1/ --exclude "*" --include "sealed/*" --profile fuelos --region us-east-1
python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/q14_full_a1 --phase unblind \
  --thresholds-sha256 <the committed sha256>
```
The cell writes into `cells/q14_full/` (`run_cells.py`), not `<run>/out/`. G-NOLEAK needs `job.log` in the run
directory.
