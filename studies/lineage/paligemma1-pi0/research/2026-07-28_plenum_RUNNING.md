# PLENUM — execution state (live handoff)

**`pending = 29` of 1054. The completion predicate (`pending == 0`) is UNMET.** This file says exactly
what is running, what will happen without intervention, and how to check. It is a pointer to artifacts,
never a substitute for them — recompute every number from `metrics.json` / `cells.json`.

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

## Queue shape (why 47 jobs buy so few cells)

| group | jobs | cells |
|---|---|---|
| U3c clean re-train | 1 | gates the next 6 |
| u3c battery (census/fc/gen/text/ctl) + held-out probe | 6 | **24** + Arm-3 adjudication |
| control clocks (**gating** — run before the faculty half) | 14 | inputs to 2 |
| U3c / U3 faculty film | 13 | 2 |
| U1 film | 7 | 0 (exploratory; its cell is VOID) |

The control clocks are deliberately ahead of the faculty batteries: the film statistic is
`onset(faculty) − acquisition(control)` and is **undefined if acquisition is undefined**. U3's first
acquisition point reads 0.0/50 episodes, so this ordering establishes whether the 13 faculty batteries
are exploratory *before* ~20 GPU-h is spent on them.

## The 29 pending, and what each needs

* **25 · the u3c row** — blocked on `plenum_a3_u3run3` (the clean re-train) and its dependency-gated
  battery. The row is being re-measured because the first U3c was trained on the battery's own VQA
  items (see §4.5 of the result doc).
* **2 · `u3c` / `u3` `dynamics/film/onset`** — need a complete checkpoint grid on both clocks.
* **2 · already terminal in code, will land as VOID at the next aggregation** —
  `pi0`/`pi05 behavior/control` (`feature_schema_incompatible`).

## Live expectations, recorded before the numbers exist

* **U3c VL loss** against the answer-prior CE **4.535**: near 4.5 ⇒ taught the answer marginal;
  ≈2–4 ⇒ content; **far below 1 ⇒ suspect another leak**; no fall ⇒ nominal intervention.
  First clean point: **3.893** (0.86× prior) — in the honest band. The two defective runs read 0.2836
  and 0.5235 at the same step.
* **Film onsets may be undefined.** If so the supported reading is *"4096 samples is below the scale at
  which LIBERO control emerges"* — U3's LM is byte-identical to PG1 and U3c's moved 0.35%, so neither
  arm lost faculties for co-training to spare — **not** "no consumption-before-acquisition ordering
  exists".
* **Arm 3 gets no verdict** until `plenum_vlheldout2` reports. It evaluates rows 8000–8256, disjoint
  from both the battery (0–4000) and the supervision slice (4000–8000).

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
