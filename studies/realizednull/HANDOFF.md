# REALIZEDNULL — handoff after S5a (session-2 relaunch: U5 committed, preflight passed; S5b rental next; 2026-11-02 UTC)

roster 5: done 5 · stopped 0 · failed 0 · cancelled 0 (gate check, U5 commit, preflight, watchdog reading, this handoff)

**S5a is done. S5b, the rental, is next.** S5a rented nothing, ran no model and changed no instance.

- **Commits on `science/realizednull`** (not merged into `main`): `5ab61f08e` (U5: construction before the arm loop
  in the main process; smoke windows 0–7 in GB-3's batches; `max_billed_h` 7; `expected_gpu` `RTX A6000`; vast
  program ceiling $42), `0974b8778` (preflight journal entry), and this handoff's commit.
- **Five-file test gate:** 196 passed, exit 0, run twice (`JOURNAL.md`, S5a entry).
- **Preflight stamp:** `infra/vast/.preflight_pass` reads `5ab61f08e`; `5ab61f08e:infra` = `HEAD:infra` =
  `08fa28e582323ff8697c574052250933b55225db` (preflight `i-0e38ca2fdccc288ca`, g6e.2xlarge, 17:02:25Z → 17:10:26Z, `PREFLIGHT PASS (T3) 5ab61f08e`; stamp sha256 `23b7d8b8…41f6d`). `ship()` compares `infra/` trees
  (`infra/vast/controller.py:186-198`), so journal and handoff commits keep the stamp valid; any edit under `infra/`
  needs a new preflight.
- **Spend:** $33.29 realized over 29 rows of `infra/vast/operations/probe_session_20261027/spend.json`; ceiling
  $42.0 (`infra/vast/budget.json`), soft line 0.8 × 42 = $33.6.
- **Liveness, 2026-11-02T17:11Z:** `vastai show instances` lists one instance, 58846849 `mendeleev_reuse_birth` (another study's; hazard (c)), and none of this study's. The preflight instance read `shutting-down` at 17:10:45Z. No S5a watchdog, poller or deadline check runs.
- Sections below this block are S4d's record. Its "Relaunch option" recipe steps 1–6 are done by S5a (U5, the
  timing in `results/q14_construct_timing/`, the preflight); step 7 onward is S5b below.

## S5b: commands (worktree root `/Users/abaybektursun/projects/interp_research-realizednull`; every `aws` call `--profile fuelos --region us-east-1`)

Resolve hazard (c) first; it is the coordinator's decision.

1. Check the stamp: `git status --porcelain -- infra` prints nothing; `git rev-parse $(cat infra/vast/.preflight_pass):infra HEAD:infra` prints one tree twice.
2. Move S4c's streamer log (hazard a), then confirm no `job_live.log`, `job.log` or `_rental_complete.json` is left at the top level:
   ```
   aws s3 mv s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/job_live.log \
     s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/attempts/2/job_live.log --profile fuelos --region us-east-1
   aws s3 ls s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/ --profile fuelos --region us-east-1
   ```
3. Watchdog under a restart loop (it exits on a `vastai` CLI timeout, `watchdog.py:73-78`; S4c entry), logging to a file followed by a Monitor:
   ```
   cd /Users/abaybektursun/projects/interp_research-realizednull/infra/vast && \
     while true; do python3 -u watchdog.py; echo "WATCHDOG-EXIT $? $(date -u +%FT%TZ)"; sleep 10; done >> <scratchpad>/watchdog_s5b.log 2>&1
   ```
   First line expected: `WATCHDOG up … ceiling=$42.0`. A line `Another watchdog owns /tmp/vast-watchdog-501-mendeleev.lock` means hazard (c) is unresolved: stop the loop and do not rent.
4. Plan, choose, rent one offer. One rental runs both cells in manifest order, `q14_smoke` then `q14_full`
   (`infra/vast/run_cells.py:81-129`):
   ```
   python3 infra/vast/controller.py plan infra/vast/manifests/realizednull_q14.json
   vastai search offers 'gpu_name=RTX_A6000 num_gpus=1 verified=true rentable=true' -o dph --raw   # read-only: cpu_name, cpu_cores_effective, cpu_ram
   python3 infra/vast/controller.py rent infra/vast/manifests/realizednull_q14.json <offer_id>
   ```
   - The offer: RTX A6000, host RAM ≥ 56 GiB (the cell asserts it), CPU per hazard (b).
   - `plan` now lists only RTX A6000 (`expected_gpu`, `controller.py:89-91`). No A6000 has passed the base filter
     (`controller.py:39-41`, bandwidth cost ≤ $0.0001/GB) since 2026-11-01, so `plan` may list none. S4c then
     rented from the read-only search under a dated deviation in
     `infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`; log the same if it recurs.
   - An auto-respawn also goes through `search_offers` with the base filter, so with no A6000 passing it,
     `controller.py respawn` asserts "no offers left" and creates nothing.
5. Absolute deadline. Each watchdog restart resets its `run_t0` (`watchdog.py:276-277`), so its `max_billed_h` clock
   and its open-spend estimate restart with it. At the first `running` read T_run (UTC), start:
   ```
   DEADLINE=$(( $(date -j -u -f "%Y-%m-%dT%H:%M:%SZ" "<T_run>" +%s) + 7*3600 ))
   while [ "$(date +%s)" -lt "$DEADLINE" ]; do sleep 60; done
   vastai show instances --raw | python3 -c "import json,sys; [print(i['id']) for i in json.load(sys.stdin) if i.get('label')=='mendeleev_realizednull_q14']" \
     | while read id; do python3 infra/vast/controller.py kill "$id"; done
   ```
6. The first box-speed reading: `t_con` and `t_grid_per_layer` in `live_out/q14_smoke/compute.json` and the event
   `constructed` in `live_out/q14_smoke/events.jsonl`. Under U5 both are written before the smoke's first arm.
7. Collection, each cell after its `cells/<cell>/_done.json` exists. Collect from `cells/`, never `live_out/`:
   `live_out/q14_smoke/` still holds S4c's smoke files, and the streamer's `aws s3 sync` adds and overwrites files
   but never deletes them.
   ```
   aws s3 sync s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/cells/q14_smoke/ \
     studies/realizednull/results/q14_smoke_a2/ --exclude "sealed/*" --exclude "banks.npz" --exclude "grams_c.npz" --profile fuelos --region us-east-1
   aws s3 sync s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/cells/q14_full/ \
     studies/realizednull/results/q14_full_a1/ --exclude "sealed/*" --exclude "banks.npz" --exclude "grams_c.npz" --profile fuelos --region us-east-1
   aws s3 cp s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/job.log \
     studies/realizednull/results/q14_full_a1/job.log --profile fuelos --region us-east-1
   ```
8. Thresholds commit, before any `sealed/` file is listed or synced:
   ```
   python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/q14_full_a1 --phase discovery
   shasum -a 256 studies/realizednull/results/q14_full_a1/thresholds.json   # into JOURNAL.md, then commit that file alone:
   git add studies/realizednull/JOURNAL.md && git commit -m "realizednull: session-2 thresholds sha256 before unblinding"
   ```
   Then the unblind step, once, from "Commands for a run that completes" at the end of this file.

## Watchdog spend behavior (read at `5ab61f08e`)

- **Soft line: warns only.** `policy.py:203-204` returns `"soft"` when realized + open estimate + one hour at the
  open rate ≥ 0.8 × ceiling. `watchdog.py:218-223` prints `BUDGET-SOFT …` once per state change; `watchdog.py:240`
  acts only on `"hard"`. $33.29 + one hour of an A6000 (about $0.55) ≥ $33.6, so `BUDGET-SOFT` prints on the first
  `running` poll and the work continues.
- **Hard limit: destroys every program instance.** `policy.py:201-202` returns `"hard"` when realized + open
  estimate ≥ $42. `watchdog.py:240-245` destroys every `mendeleev_*` instance, stamps `killed_budget` and skips the
  rest of the poll, so nothing respawns. Headroom $8.71 is about 15.8 h at $0.553/h, so `max_billed_h` 7
  (`policy.py:122-124`, class `ceiling`, no respawn at `watchdog.py:326-331`) fires first. The open estimate counts
  only `running` instances, and only since this watchdog process saw them start (`watchdog.py:212-217`).

## Hazards

**(a) S4c's `job_live.log`. The move in step 2 is needed.** The file at
`s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/job_live.log` is rental 2's last streamer copy
(written about 11:12Z on 2026-11-02; the S4d record lists it, and no S5a call read S3).
- On every `running` poll the watchdog reads that key's age (`watchdog.py:289`, `:303`). Above 480 s,
  `policy.py:125-130` returns a kill of class `infra`, and `watchdog.py:332-340` destroys the box and respawns.
- The new box overwrites the key only from its onstart streamer (`controller.py:229-240`). That loop starts after
  the code download and extraction. Its first copy fails without output if `lifecycle.sh` has not yet created
  `/workspace/job.log`, and then it sleeps 60 s. The watchdog polls every 60 s, so its first `running` poll can read
  S4c's copy and kill a healthy box.
- `archive_attempt` (`watchdog.py:116-126`) moves the key only inside `respawn()` (`:198`), after a kill;
  `controller.py rent` and `ship()` never touch it. With no key, the age is unknown and `policy.py:126-127` uses the
  run time, so nothing fires in the first 480 s. The server-side reaper reads the same key (`reaper_lambda.py:79`;
  kill above 1800 s outside loading, `policy.py:186-189`).
- No `job.log` or `_rental_complete.json` should be at the top level: rental 2 was destroyed from outside, so its
  lifecycle trap shipped neither, and rental 1's were moved to `attempts/1/`. Step 2's `ls` confirms it.
- Collision: the spend record counts one auto-respawn for `realizednull_q14` (58796428), so a respawn during S5b
  would also archive into `attempts/2/` (`watchdog.py:193-198`). The bucket is versioned with deny-delete-version,
  so S4c's copy stays as a noncurrent version.

**(b) Box speed.** The S4c box (Xeon E5-2699 v4, 11 effective cores) spent at least 1.863 h on `construct_all` for
the smoke (96 grid scans and 6 draws on a 4-window Σ) without finishing. The laptop does the same work on a
synthetic rank-2048 Σ in 5.3 min (`results/q14_construct_timing/time_5120_smoke_rank2048.json`). So the offer's CPU
matters: `plan` prints only `ram=…GB/…c`; the read-only search in step 4 gives `cpu_name`. The smoke's `t_con` and
`t_grid_per_layer` are the first reading of the box's speed. `t_grid_per_layer` does not depend on the Gram's
values: about 3 s per layer at laptop speed, about 10 s at g6e.2xlarge speed, 60 s or more at the S4c box's speed.
The S5a entry projects the full cell at 3.24 h, 3.66 h and at least 6.8 h for those three speeds.

**(c) A second study shares the vast program namespace (found at 2026-11-02T17:11Z).** REUSE
(`/Users/abaybektursun/projects/interp_research-reuse`, branch `research/reuse`) has instance 58846849
(`mendeleev_reuse_birth`, RTX PRO 5000, $0.756/h, running since 16:09:53Z) and a watchdog that holds
`/tmp/vast-watchdog-501-mendeleev.lock`: pid 24526 at 17:05Z, pid 74515 from 17:10:38Z (it restarts). From the code, which is identical in both worktrees:
- S5b's watchdog cannot start while REUSE's runs (`watchdog.py:55-65`).
- REUSE's watchdog supervises every `mendeleev_*` instance (`watchdog.py:81-82`), so it would supervise S5b's box
  under REUSE's `budget.json` (ceiling $36.0) and REUSE's copy of the spend record ($32.12 realized over 27 rows,
  without S4c's $1.165). Its hard line fires when the open estimate of all running instances reaches $3.88 and then
  destroys every `mendeleev_*` instance, S5b's included.
- S5b's own watchdog, holding the lock, would do the same to REUSE's box at $42.
The coordinator decides before S5b rents: run the rentals one after the other, or one watchdog with one spend
record and one ceiling.

## Open

- The stop rule on the smoke's projection. U4 applied §6.6's row "smoke timing projects R2 above 4 GPU-h" to session
  2 by analogy. U5 raises `max_billed_h` to 7 and leaves §6 unchanged. The S5a projections (3.24 h, 3.66 h, ≥ 6.8 h)
  fall on both sides of 4 h, so S5b needs the rule stated before the smoke's `t_con` is read.
- Vast credit: 29.3938 at the S4c reading, before REUSE's current rental.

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
