# MENDEL — handoff after session 1

**MENDEL roster: 12 run · 5 unrun · 6 blocked/parked (of 23: 19 arms + 4 gates)**

Written by `scripts/mendel_session_end.sh` at 2026-08-19T18:54:24Z, commit
`b7d9eff69d752a0f14eac0b339a031d489a8a1ba` on `science/mendel`.

## Roster

```
arm    kind   wave  state    verdict
G1     GATE   W0    BANKED   MIXED
G2     GATE   W0    BANKED   MIXED
G3     GATE   W0    BANKED   CONFIRMED
G4     GATE   W0    BANKED   REPRODUCED
MN-1   MDE    W1    BANKED   INHERITED-BEYOND-TRAFFIC
MN-2   ARM    W1    PLANNED  -
MN-3   ARM    W1    PLANNED  -
MN-4   ARM    W1    BANKED   NO-REACH
MN-5   ARM    W1    BANKED   NO-TIER-BEATS-DW
MN-6   ARM    W1    BANKED   LORA-RESPECTS-CORE
MN-7   ARM    W1    BLOCKED  -
MN-8   ARM    W1    BANKED   AMBIGUOUS
MN-9   ARM    W1    BANKED   UNEXCEPTIONAL
MN-10  ARM    W1    BANKED   NO-VARIANT-PASSES
MN-11  CHART  W1    BANKED   DISCOVERY-REGISTERED
MN-12  ARM    W1    PLANNED  -
MN-13  ARM    W2    BLOCKED  -
MN-14  ARM    W2    BLOCKED  -
MN-15  ARM    W3    BLOCKED  -
MN-16  ARM    W3    PLANNED  -
MN-17  ARM    W3    PLANNED  -
MN-18  ARM    W3    BLOCKED  -
MN-19  ARM    W4    BLOCKED  -

ledger/artifact audit: clean
```

## Exact next action

Collect mendel_ftfam_v2 (bounded, 10 FTs) -> journal MN-2 and run MN-12 (mendel_mn12_kernel) against its vectors. mendel_ftfam_v1 (24 FTs) may be reaped; its per-cell colenergy vectors survive in S3 either way.

## Resume steps

1. `cd ../ntm-frozen-gemma-mendel && git status --porcelain` — must be clean before any launch;
   `pg run` tars the WORKING TREE, so a dirty tree ships code no commit contains.
2. `bash scripts/mendel_check.sh` — py_compile, pyflakes, the 23-row roster, and the dry-run gate.
3. `./infra/aws_pg/pg ps` — the Standard quota is 16 vCPU, so at most TWO r7i.2xlarge jobs run
   concurrently; a third fails with VcpuLimitExceeded.
4. `python3 scripts/mendel_stamp.py` immediately before each launch, in the same step.
5. Poll `out/metrics.json`, never `job.log`.

## Open jobs

i-0ff8bceb9d328e4b3    r7i.2xlarge    mendel_ft_family running        0.40h  (set price)

## Where things live

- freeze record: `studies/lineage/paligemma1-pi0/research/2026-08-19_mendel_freeze.md` (amendments A1–A12)
- science journal: `studies/lineage/paligemma1-pi0/research/2026-08-19_mendel_journal.md` (append-only; predictions before scoring)
- arm ledger: `studies/lineage/paligemma1-pi0/research/mendel_arms.tsv` · banked artifacts: `studies/lineage/paligemma1-pi0/research/mendel/`
- infrastructure log: `infra/aws_pg/operations/mendel/OPERATIONS.md` (never the journal)
