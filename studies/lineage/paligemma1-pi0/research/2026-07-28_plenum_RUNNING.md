# PLENUM — execution state (live handoff)

**Every cell-deciding job is terminal.** `plenum_film_U3_00004096_ctl3` reached `exit=0`. The only
job in flight is the final aggregation `plenum_agg_final2`. Recompute every number from
`metrics.json` / `cells.json` — this file is a pointer, never a substitute.

## Before you report progress, run this

```sh
./infra/aws_pg/pg_alive.sh plenum        # exits 1 with VERDICT: IDLE when nothing is running
```

Work stalled for **25.6 hours** on 2026-07-30→31 with zero jobs and zero S3 writes, because the
map-closing fix was committed (`b78cb93`, 07-30 18:58) and never launched while a watcher sat on a
prefix nobody was going to write. Its silence was read as "still running." **Silence is not evidence
of work** — `nothing happening` and `working fine` produce the identical observation unless you check.
Within the hour it recurred in a second form: a relaunch into a prefix already holding a **two-day-old**
`STATUS` read that stale `exit=0` as this run's success. `pg_alive.sh` reports both.

Two rules that follow, and they are cheap:
* **Launch in the same turn you commit the fix.** "The code is right" ≠ "the artifact is regenerated."
* **Iterate on the cheap path.** The aggregation ran 11× at ~2–3 h each because its expensive stage is
  corpus CIDEr — *a deterministic function of banks that had stopped changing* — and every defect
  found lived in code that runs **after** it. A forced-choice-only run (`--fc` without `--gen`)
  reproduces the same check in **10 minutes**. Run the expensive path once, at the end.

## What the final aggregation must produce

`plenum_agg_close2` left `pending = 8`, and they are exactly:

```
u3c|behavior/{caption,grounding,ocr,vqa}/{forced_choice,generation}
```

They were **already measured** — by `plenum_fc_u3c3` and `plenum_gen_u3c3`, both `exit=0`. They showed
pending only because the launcher discovers census/text/sae/control shards from S3 but keeps the
forced-choice and generation lists **hardcoded** (deliberately, for sample-poolability) and those two
prefixes were never added. Fixed in `plenum_agg_launch.sh` lines 41 and 49.

All 8 are verified producible from the banks, not assumed:

| cell | source | evidence |
|---|---|---|
| 4 × forced_choice | `plenum_fc_u3c3` | emitted by the FC-only probe `plenum_agg_fcprobe` (exit=0) |
| caption/generation | `plenum_gen_u3c3` | corpus row present: 2000 `cand` + 2000 `ref` |
| grounding/ocr/vqa generation | `plenum_gen_u3c3` | `per_item` 1975 / 2000 / 4000 |

## The contamination stamp was keyed on the cell id, not the weights

`plenum_aggregate.py` stamped `contaminated: True` on `u3c`'s VQA cells unconditionally. But the
contamination was **fixed at source** — the re-trained U3c supervises rows [4000,8000) while the
battery evaluates [0,4000) — so the stamp marked the *clean* re-measurement contaminated, and its
scope text ("U3c−U3 must not be read on this faculty") would have suppressed the §6 contrast on **the
one faculty Arm 3 intervenes on**.

Now resolved from each shard's sibling `metrics.json`, failing loud on unknown provenance. Verified
across all 33 FC/GEN shards: exactly **2** declare `u3c`, both the clean shard `6b930e59ce8ca3c2`.

| quantity | value |
|---|---|
| contaminated run | 0.8618 |
| clean run (disjoint stream) | **0.8460** |
| attributable to the overlap | **0.0158** |
| remaining, over PG1's 0.7815 ceiling | **+0.0645** — real, and the thing to explain |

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
Sharp fall then plateau by ~2560; a leak would keep declining. Two earlier runs failed to establish
this (newline target, then answer-in-the-prefix), either of which would have manufactured `U3c ≈ U3`.

**`H_recipe-causal` is still not adjudicated** and cannot be at this budget: U3's LM is byte-identical
to PG1, so it loses no faculties for co-training to spare.

## Remaining cells that are terminal but not `measured`

| cells | state | basis |
|---|---|---|
| 2 | `VOID / feature_schema_incompatible` | π0/π0.5 control — refused cold, in training, and from a step-0 checkpoint |
| 1 | `VOID / feature_schema_incompatible` | π0 film onset — acquisition clock unmeasurable |
| 2 | measured-**undefined** | u3/u3c film onset — 150 endpoint episodes, zero successes |

## The exploratory tail is not a gate

`acquisition_step` returns `None` from the **final** pc_success alone (its first branch), so the film
onset cells are already terminal. The queued U1/U3/U3c faculty batteries cannot change a cell. The
drainer and the closeout watchers were **stopped** on 07-31 — they were launching GPU work that could
not move the deliverable, and one of them was the watcher whose silence caused the stall. If you want
the exploratory content, relaunch deliberately; do not leave a drainer running as a substitute for
driving.

## Live expectations, as corrected by the measurements

* **Held-out VL CE is the estimator; single-item training losses are not.** The training trajectory is
  one item per checkpoint at batch 1 and ranges 0.036–3.893 legitimately. Earlier readings of
  individual draws — alarm at 0.036, reassurance at 3.893 — were over-interpretations.
* **Two level-based thresholds are withdrawn:** *"below `e^(−1)`=37% average probability implies a
  leak"* (a competent VQA model exceeds it) and *"held-out CE far below 1 implies a leak"* (step 0 is
  already 1.705, because PG1 has real VQA ability). **The structural test — rows the model cannot have
  seen — held every time the thresholds did not.** Build the test that cannot be fooled, not the
  threshold that flags suspicion.
* **Film onsets are undefined, and the reading is about the budget.** 150 endpoint episodes across
  U3/U4/U3c with zero successes ⇒ `acquisition_step` returns None. Supported: *4096 steps at batch 1
  is below the scale at which LIBERO control emerges.* NOT supported: *no consumption-before-
  acquisition ordering exists* — that needs an arm that acquired control.

## Do not re-derive these from prose

`docs/BASELINES.md` + `scripts/compute_baselines.py` for any baseline. Every number in the result doc
cites its artifact. The banked-vs-trained asymmetry has bitten four times (LIBERO camera schemas,
feature-schema pairing, normalization format, processor files): **a unit built for a pipeline is not
interchangeable with a unit that pipeline produced.**

Quotas that bind: **Standard (CPU) on-demand = 16 vCPU**, **G (GPU) = 32 vCPU** — one `r7i.4xlarge`
saturates all CPU capacity, so prefer 2xlarge. Terminated instances hold quota for minutes.
