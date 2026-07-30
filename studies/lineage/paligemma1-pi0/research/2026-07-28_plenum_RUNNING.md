# PLENUM — execution state (live handoff)

**One cell-deciding job remains.** `plenum_film_U3_00004096_ctl3` (U3's final-checkpoint control clock).
When it lands, every cell is decided and the closeout fires automatically. Recompute every number from
`metrics.json` / `cells.json` — this file is a pointer, never a substitute.

## Arm 3 has a verdict on its intervention

`plenum_vlheldout5` (exit=0), held-out VQA CE on rows **8000–8256** — disjoint from the battery's
0–4000 and the supervision's 4000–8000, so leakage is excluded by construction:

| step | held-out CE | × prior 4.6485 |
|---|---|---|
| 0 | 1.7050 | 0.367 |
| 512 | 0.9307 | 0.200 |
| 2560 | 0.7092 | 0.153 |
| 4096 | **0.7062** | 0.152 |

`{"drop": 0.9988, "generalises": true}` — **the §2.3 co-training intervention has measured strength.**
Sharp fall then plateau by ~2560; a leak would keep declining. Two earlier runs failed to establish this
(newline target, then answer-in-the-prefix), either of which would have manufactured `U3c ≈ U3`.

**`H_recipe-causal` is still not adjudicated** and cannot be at this budget: U3's LM is byte-identical to
PG1, so it loses no faculties for co-training to spare.

## Expected final map (from measurements in hand)

| cells | state | basis |
|---|---|---|
| 24 | measured | clean u3c row, shard sha `6b930e59ce8ca3c2`, P2 passing |
| 2 | `VOID / feature_schema_incompatible` | π0/π0.5 control — refused cold, in training, and from a step-0 checkpoint |
| 1 | `VOID / feature_schema_incompatible` | π0 film onset — acquisition clock unmeasurable |
| 2 | measured-**undefined** | u3/u3c film onset — 150 endpoint episodes, zero successes |

⇒ `pending` should reach **0**. Row 14 of the result doc's prediction grid has recorded this predicate as
unmet all session; the closeout's completeness gate is what settles it.

## The 31 remaining queued jobs are EXPLORATORY

`acquisition_step` returns `None` from the **final** pc_success alone (its first branch), so the film
onset cells are already terminal. The queued U1/U3/U3c faculty batteries cannot change a cell. The
closeout therefore gates on `DECIDERS`, not on queue depth, and records the tail in its outcome audit.

## What finishes this without a human

Two background processes on the control plane:

| process | role |
|---|---|
| `infra/aws_pg/plenum_drain.sh /tmp/q2.txt` | the ONLY launcher. Drains the queue in priority order, retries only the head, per-line attempt cap, sets aside unlaunchable entries into `/tmp/q2.txt.failed`, honours a 6th queue field naming a job that must reach terminal state first. |
| `infra/aws_pg/plenum_finish.sh /tmp/q2.txt` | waits for an empty queue AND zero live `pg-*` instances, audits every launched job's STATUS and names any that did not exit 0, then runs the final aggregation → MAP render → figures → completeness gate → commit. |

If they are dead, restart both (order matters only in that the drainer should exist first):

```sh
nohup ./infra/aws_pg/plenum_drain.sh  /tmp/q2.txt >/dev/null 2>&1 &
nohup ./infra/aws_pg/plenum_finish.sh /tmp/q2.txt >/dev/null 2>&1 &
```

**Verify there is exactly one drainer** — competing launchers caused two duplicate-instance incidents
in this run (two jobs writing one S3 prefix, overwriting each other's metrics):

```sh
ps aux | grep "[p]lenum_drain.sh" | wc -l   # must be 1
```

## What the run cost, in jobs per cell

| group | jobs | cells bought |
|---|---|---|
| U3c re-trains (3 attempts) | 3 | gated the row; two discarded for defects |
| u3c battery ×3 attempts | 15 | **24** (only the third attempt is usable) |
| held-out probe ×5 attempts | 5 | Arm-3 adjudication (only the fifth ran) |
| control clocks | 14 | inputs to 2 |
| faculty films (U3c/U3/U1) | 28 | 0 — exploratory once acquisition came back undefined |

The battery and probe were repeated because of defects found *after* they ran, not because of flaky
infrastructure: a VQA train/test overlap, a stale-weights read, a straddled publish, and two missing
dependencies. Each repeat was cheaper than the wrong number it replaced.

## Live expectations, as corrected by the measurements

* **Held-out VL CE is the estimator; single-item training losses are not.** The training trajectory is one
  item per checkpoint at batch 1 and ranges 0.036–3.893 legitimately. My earlier readings of individual
  draws — alarm at 0.036, reassurance at 3.893 — were over-interpretations. The probe's 256-row mean is
  what the prior was built to be compared against.
* **Two level-based thresholds of mine were miscalibrated** and both are withdrawn: *"below `e^(−1)`=37%
  average probability implies a leak"* (a competent VQA model exceeds it) and *"held-out CE far below 1
  implies a leak"* (step 0 is already 1.705, because PG1 has real VQA ability). **The structural test —
  rows the model cannot have seen — held every time the thresholds did not.** Build the test that cannot
  be fooled, not the threshold that flags suspicion.
* **Film onsets are undefined, and the reading is about the budget.** 150 endpoint episodes across
  U3/U4/U3c with zero successes ⇒ `acquisition_step` returns None. Supported: *4096 steps at batch 1 is
  below the scale at which LIBERO control emerges.* NOT supported: *no consumption-before-acquisition
  ordering exists* — that needs an arm that acquired control.

## If a job fails

The closeout names it. Re-queue by appending to `/tmp/q2.txt`:

```
<s3-suffix>|<module>|<args>|<budget-min>|<instance-types>[|<wait-for-prefix>]
```

Quotas that bind: **Standard (CPU) on-demand = 16 vCPU**, **G (GPU) = 32 vCPU** — one `r7i.4xlarge`
saturates all CPU capacity, so prefer 2xlarge. Terminated instances hold quota for minutes.

## Do not re-derive these from prose

`docs/BASELINES.md` + `scripts/compute_baselines.py` for any baseline. Every number in the result doc
cites its artifact. The banked-vs-trained asymmetry has bitten four times (LIBERO camera schemas,
feature-schema pairing, normalization format, processor files): **a unit built for a pipeline is not
interchangeable with a unit that pipeline produced.**
