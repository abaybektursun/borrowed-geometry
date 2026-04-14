# ntm-frozen-gemma-fork — fork workspace

Parallel workspace for the audit/analysis fork. Original project lives at
`../ntm-frozen-gemma/` and is being actively worked on by the primary agent.
**Nothing in `../ntm-frozen-gemma/` is touched from here.**

This fork holds documentation, plans, and per-experiment work logs that
should not race with the primary agent's edits.

## Layout

```
ntm-frozen-gemma-fork/
├── README.md                  (this file)
└── experiments/
    ├── README.md              (per-experiment index + status table)
    ├── EXP-001-A0-lstm-baseline.md
    ├── EXP-002-A1-identity-control.md
    ├── EXP-003-A2-random-gemma-control.md
    ├── EXP-004-A5-frozen-valley.md             ← headline result
    ├── EXP-005-A3-early-layers.md              ← planned (depth control)
    ├── EXP-006-A4-late-layers.md               ← planned (depth control)
    └── EXP-007-seed-1337-replication.md        ← planned (variance)
```

## Pointers to the original project

All paths in the experiment files that look like `results/A5/42/metrics.json`
or `configs/A5.yaml` or `src/backbone.py` refer to the **original** project
tree at `../ntm-frozen-gemma/`. They are not symlinks; they are documentation
references for the reader.

If you want to read those files from inside this fork:

```bash
ls ../ntm-frozen-gemma/results/A5/42/
cat ../ntm-frozen-gemma/configs/A5.yaml
```

## Why this fork exists

The primary agent is mid-run with active processes on the H100 and ongoing
file edits. To produce documentation, audit responses, and experiment plans
without colliding with those edits, work happens here in a sibling
directory. When the primary agent is done, the experiment files can be
copied into `../ntm-frozen-gemma/experiments/` (or just left here as fork
output).

## Status snapshot (2026-04-14)

- **Hypothesis** (compression-valley substrate for differentiable memory):
  supported at n=1 by EXP-004. See that file for details.
- **Critical missing work**:
  1. EXP-007 (seed 1337 for A1/A2/A5) — variance.
  2. EXP-005 (A3 early layers) and EXP-006 (A4 late layers) — depth
     controls; without these the claim is "frozen Gemma helps", not
     "compression valley specifically helps".
  3. Investigation of A5 step-40k transient (single-step gradient spike).
  4. Stats matcher recalibration with full ~1000-token corpus.
- **Recommendation**: do not write up the result before EXP-005, EXP-006
  and EXP-007 land. Current evidence is directional and dramatic but
  rests on n=1.

For the chronological session-by-session narrative of work done so far
(from the primary agent's session, before this fork), see
`../ntm-frozen-gemma/WORK_LOG.md`.
