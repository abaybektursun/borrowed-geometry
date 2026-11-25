# MENDEL — handoff after session 2

**MENDEL roster: 18 run · 0 unrun · 5 blocked/parked (of 23: 19 arms + 4 gates)**

Written by `scripts/mendel_session_end.sh` at 2026-08-19T21:21:07Z, commit
`8b80b7ef097831234ab1b5a7c166110ee4a809c4` on `science/mendel`.

## Roster

```
arm    kind   wave  state    verdict
G1     GATE   W0    BANKED   MIXED
G2     GATE   W0    BANKED   MIXED
G3     GATE   W0    BANKED   CONFIRMED
G4     GATE   W0    BANKED   REPRODUCED
MN-1   MDE    W1    BANKED   INHERITED-BEYOND-TRAFFIC
MN-2   ARM    W1    BANKED   ENERGY-ONLY
MN-3   ARM    W1    BANKED   NO-TRANSFER
MN-4   ARM    W1    BANKED   NO-REACH
MN-5   ARM    W1    BANKED   NO-TIER-BEATS-DW
MN-6   ARM    W1    BANKED   LORA-RESPECTS-CORE
MN-7   ARM    W1    BANKED   SPAN-CLEAN
MN-8   ARM    W1    BANKED   AMBIGUOUS
MN-9   ARM    W1    BANKED   UNEXCEPTIONAL
MN-10  ARM    W1    BANKED   NO-VARIANT-PASSES
MN-11  CHART  W1    BANKED   DISCOVERY-REGISTERED
MN-12  ARM    W1    BANKED   AMBIGUOUS
MN-13  ARM    W2    BANKED   AMBIGUOUS
MN-14  ARM    W2    BLOCKED  -
MN-15  ARM    W3    BLOCKED  -
MN-16  ARM    W3    BLOCKED  BLOCKED-WITH-UNLOCK
MN-17  ARM    W3    BANKED   GENERIC-MOTION
MN-18  ARM    W3    BLOCKED  -
MN-19  ARM    W4    BLOCKED  -

ledger/artifact audit: clean
```

## Exact next action

MENDEL's runnable surface is EXHAUSTED: 18 of 23 rows banked, 0 unrun, 5 blocked with artifact-backed reasons. No arm is waiting on compute. The next action is NOT another MENDEL arm — it is to decide whether any of the five blocked rows has become unblockable outside this program (MN-15 and MN-19 need queue items 96/97 from the COPERNICUS executor relay; MN-14 needs a tier-1 predictor that MN-5 showed does not exist; MN-18 and MN-13's Bures leg need a repaired-Bures instrument that MN-10 showed does not exist). If none has, MENDEL is closed and the transferable results are MN-7 (SPAN-CLEAN, the cleanest instrument in the program) and the MN-2/MN-6 avoidance pair, both of which are DIAGNOSTIC and do not clear the predictive-and-novel-and-practical bar on their own.

## Resume steps

1. `cd ../ntm-frozen-gemma-mendel && git status --porcelain` — must be clean before any launch;
   `pg run` tars the WORKING TREE, so a dirty tree ships code no commit contains.
2. `bash scripts/mendel_check.sh` — py_compile, pyflakes, the 23-row roster, and the dry-run gate.
3. `./infra/aws_pg/pg ps` — the Standard quota is 16 vCPU, so at most TWO r7i.2xlarge jobs run
   concurrently; a third fails with VcpuLimitExceeded.
4. `python3 scripts/mendel_stamp.py` immediately before each launch, in the same step.
5. Poll `out/metrics.json`, never `job.log`.

## Open jobs



## Where things live

- freeze record: `studies/lineage/paligemma1-pi0/research/2026-08-19_mendel_freeze.md` (amendments A1–A12)
- science journal: `studies/lineage/paligemma1-pi0/research/2026-08-19_mendel_journal.md` (append-only; predictions before scoring)
- arm ledger: `studies/lineage/paligemma1-pi0/research/mendel_arms.tsv` · banked artifacts: `studies/lineage/paligemma1-pi0/research/mendel/`
- infrastructure log: `infra/aws_pg/operations/mendel/OPERATIONS.md` (never the journal)
