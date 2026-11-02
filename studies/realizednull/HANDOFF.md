# REALIZEDNULL — handoff after S4c (session 2 attempted on vast.ai, 2026-11-02 UTC)

roster 10: done 5 · stopped 1 · failed 1 · cancelled 3

- **Done:** preflight at `a77ea3db9`; five-file gate (194 passed); plan; collection of the smoke's open files with
  the sample check; spend record.
- **Stopped:** the `q14_smoke` cell on instance 58796532. It was destroyed at the 11:12:42Z cutoff, still inside
  `construct_all` after 1 h 50 min.
- **Failed:** rental 1 (instance 58792723, offer 58617054). Its net probe measured 2.0 MB/s, below the 10 MB/s floor.
- **Cancelled:** the watchdog's auto-respawn onto a CMP 170HX (58796428, destroyed while loading); `q14_full`
  (never started); the discovery phase and the thresholds commit (no full-cell run exists).

**Outcome:** no session-2 verdict, no `thresholds.json`, nothing to unblind. Session 1's verdict
(`BEYOND-COSTLIER`, `LOW-POWER`, `RESULT.md`) stands alone, as §3.8's standing rule says.

## Nothing running

- 2026-11-02T11:17:47Z: `vastai show instances --raw` → `[]`. `./infra/aws_pg/pg ps` → "no pg-lineage instances
  running -> $0 GPU spend".
- EC2 (`fuelos`, us-east-1): no pending or running instance. The only non-terminated one is `i-04ae115b46ccd1c62`
  (`gpu-l40s-dev`, g6e.2xlarge), which is **stopped**; it was launched 2026-03-31, is not this study's, and was
  left alone. The preflight box `i-03c25a8b0c5867a66` terminated itself.
- No watchdog, poller or deadline process is left on the laptop.
- Spend: **$1.165** (vast invoices; GPU-billed 2.055 h). Credit is now 29.3938.
  `infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md` has the per-instance table. Measured
  bandwidth charge: $0.002.

## What the session measured (`JOURNAL.md`, the four S4c entries)

1. **The full cell does not fit `max_billed_h` 4 on this code and box class.**
   - `s_fwd` was 0.266 s per window before the construction thread started.
   - It was about 0.72 s while the thread ran, because the thread takes CPU from the forward loop.
   - `construct_all` on the smoke's 4-window Σ ran over 1 h 50 min without returning. That is the 96 grid scans
     (the same ones the full cell runs) plus 6 draws.
   - The full cell's 41,422 window forwards alone take 2.5–3.1 h at the uncontended rate.
   - `t_con` and `t_grid_per_layer` were never written: the cell writes them only after `construct_all` returns.
2. **G14-PRE on the smoke failed, and the cause looks like batch shape, not the host.**
   - Three high-cost arms missed rel 1e-3: anti32 2.75e-3, topsigma32 1.28e-3, topenergy32 2.00e-3.
   - On windows 0–3 all 13 G14-PRE arms reproduce GB-3's per-window NLL bit for bit (maximum difference 0.0).
   - Windows 4–5 differ by up to 0.012 nats/token. The smoke batches them as [4, 5]; GB-3 batched [4–7].
   - The full cell batches 0–97 as GB-3 did. Its G14-PRE has not been observed.
3. **Every other smoke check passed:** G-ENV (sdpa), text probe `causal`, 100/100 input hashes, corpus, provenance
   `a77ea3db9…`, 48 × 5120, peak GPU memory 38.65 GiB, identity arms exact.
4. **The sample check passed on 8 smoke sample files, every position checked:**
   - input = the decoded 512-token window, with no BOS;
   - targets = the corpus ids[1:];
   - the logged value is the log-softmax at the target;
   - each file has a right and a wrong example (`none`, window 4: 429 of 511 right).

## Decisions for the user (scope; nothing here was changed)

1. **The full cell's time.** These options need a code change, a new preflight and a fresh rental:
   - build the constructions before the arm loop, not in a thread beside it;
   - run the grid scans and draws in a process, not a thread, or on more cores;
   - raise `max_billed_h` (manifest change);
   - use the AWS fallback, which needs its two §3.8 conditions met (48 h with no qualifying A6000 offer, or two
     failed starts).

   Before any of these, measure `t_grid_per_layer` and `t_con` at d = 5120 on a full-rank Σ. Neither exists yet.
2. **The smoke's G14-PRE on windows 0–5 cannot pass as written.** Windows 4–5 cannot batch as GB-3's [4–7] in a
   6-window cell. Two code options: run the smoke on windows 0–7, or batch it as GB-3 did. The registered gate is
   the full cell's G14-PRE on 0–97, which the smoke does not decide.
3. **G-SCALE at 14B** is 4.13 on GB-3's banked numbers, against the frozen floor of 5 (`HANDOFF_q14.md`). Read
   by its rule, a complete session-2 run is expected to be `RUN-DOES-NOT-COUNT`. That question is still open.
4. **The offer filter.** No RTX A6000 has passed the base filter in any plan since 2026-11-01. Both rentals here
   were dated deviations.
   - Rental 1's host (m149573) is now excluded as `slow_net`.
   - Rental 2's host (m51579, $0.553/h, 2.3 Gb/s, 11-core Xeon E5-2699 v4) loaded in 6 min and was healthy.

## State

- Branch `science/realizednull`, worktree `/Users/abaybektursun/projects/interp_research-realizednull`.
- This session's commit holds:
  - the journal, this handoff and the operations record;
  - the spend record (`infra/vast/operations/probe_session_20261027/spend.json`, `spend_invoices_raw.json`);
  - the smoke's open files under `results/q14_smoke_a1/`: the top-level JSON, `job_live.log`, `coverage.json`
    and the 8 checked samples.
  - The other 30 smoke sample files stay untracked. They are on S3 under
    `s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/live_out/q14_smoke/samples/smoke/`.
- **The preflight stamp no longer covers HEAD.** `infra/vast/.preflight_pass` reads `a77ea3db9`, but this commit
  changes `infra/` (spend record, operations record). Any rent needs a new `bash infra/vast/launch_preflight.sh`;
  move the untracked `infra/pg/realizednull_provenance.json` aside while it runs.
- Untracked and left so: `infra/pg/realizednull_provenance.json`; `S4_staging.md` (the S4b log, not committed by
  its writer); session 1's 406 sample files and `sealed/corpus_f.json` under `results/pg1_full_a1/`.
- S3: `results/mdl/mendeleev_realizednull_q14/` holds `code.tar.gz`, `manifest.json`, `job_live.log`,
  `live_out/` (the smoke) and `attempts/1/` (rental 1's net-probe failure). Nothing under `cells/`.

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
