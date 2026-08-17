# COPERNICUS HANDOFF — end of session 1

Written by `scripts/copernicus_session_end.sh` at 2026-08-17T22:14:55Z.
Commit: 8d2a0d3b7dbaa7d8b7c1b2a0e642f82316991671 on science/copernicus.

## Roster headline
```
ROSTER 43 arms — BANKED=6 · PARKED=2 · PLANNED=35
```

## EXACT NEXT ACTION

Launch CO-A1r (v0.8 §A1), then CO-A2n (§A2), then the W-F CPU tier.

## Open jobs
```
INSTANCE               TYPE           JOB              STATE         UPTIME  COST
i-06a012e3fc2a67b8f    r7i.2xlarge    darwin_w0_census running        1.23h  (set price)
```
(in-flight COPERNICUS instances: 0)

## Resume steps

1. `cd ../ntm-frozen-gemma-copernicus` and confirm `.pgvenv` symlink resolves.
2. Read `2026-08-17_copernicus_amendment_v08.md`, then the journal tail, ledger, report.
3. `bash scripts/copernicus_check.sh` must pass before any launch.
4. Continue at the EXACT NEXT ACTION above; stop only at arm boundaries.

## Ledger snapshot
```
# COPERNICUS arm ledger. Tab-separated. One line per arm; edit the line, never the layout.
# kind  PRIM=confirmatory primary (k=2) | VERD=verdict-bearing (gate §6.3) | CHART=charter, no verdict | RIDE=rider, no budget row
# state PLANNED | BLOCKED | RUNNING | BANKED | VOID | PARKED        wave WF(free/CPU) W0 W1 W2 RES(curiosity)
# verdict = the frozen token only, never a number. artifact = S3/results prefix.
#arm	kind	item	wave	state	verdict	artifact
A1b	PRIM	27+87	W0	BANKED	-	results/copernicus_a1_banks (522 banks, hashes verified)
A1	PRIM	27+87	W0	BANKED	VOID-INSTRUMENT	results/copernicus_a1 (twin gate + no unflagged k; reading shipped)
A2	PRIM	86	W0	BANKED	MECHANISM-CLEAN	results/copernicus_a2_score4 (lr ladder only; noise COVERAGE-IMPOSSIBLE)
B1	VERD	22+75	WF	PLANNED	-	-
B2	VERD	23	WF	PLANNED	-	-
B3	RIDE	24	W0	BANKED	REFUTER-FIRED	results/copernicus_a2_score4 (depth uniform: 8/16 all seeds)
B4	VERD	25	WF	PLANNED	-	-
B5	VERD	77	WF	PLANNED	-	-
B6	VERD	61	WF	PLANNED	-	-
M1	VERD	28	W1	PLANNED	-	-
M2	VERD	31	W1	PLANNED	-	-
M3	VERD	16	W1	PLANNED	-	-
M4	VERD	54	WF	BANKED	REFUTER-FIRED	results/copernicus_m4c (numbers = m4b; label corrected to §6.3)
M4r	RIDE	63	-	PARKED	-	DEFERRED-with-unlock: M4 runs from banked data, no SGD run
M5	VERD	78	W1	PLANNED	-	-
F1	VERD	74	WF	BANKED	REFUTER-FIRED	results/copernicus_f1
F2	VERD	76	WF	PLANNED	-	-
F3	VERD	15	WF	PLANNED	-	-
F4	CHART	49	WF	PLANNED	-	-
F5	VERD	50	WF	PLANNED	-	-
F6	VERD	80	WF	PLANNED	-	-
F7	CHART	43	WF	PLANNED	-	M-6 precondition VOID-INSTRUMENT, carried
F8	CHART	62	RES	PLANNED	-	-
F9	CHART	39	WF	PLANNED	-	-
F10	CHART	51	WF	PLANNED	-	unlock VERIFIED (recensus6 banks, 196 eigvec objects); needs M-9a stat defs
X1a	CHART	40	WF	PLANNED	-	shape validation
X1b	VERD	40	W1	PLANNED	-	census; runs iff >=12 repos survive X1a
X2	VERD	53+82	WF	PLANNED	-	-
X3	VERD	82	W1	PLANNED	-	-
X4	VERD	13	-	PARKED	-	no short-run dW banked anywhere; unlock = a run banking dW/Grams
X5	VERD	45	W1	PLANNED	-	-
X6a	CHART	51	W1	PLANNED	-	load fix + 2 validity gates
X6b	VERD	51	W1	PLANNED	-	re-score; runs iff X6a passes
V1	VERD	14	W2	PLANNED	-	-
V1r	RIDE	64	W2	PLANNED	-	sonification demo; parks with V1
V2	VERD	33	W2	PLANNED	-	-
V3	VERD	37	W2	PLANNED	-	-
V4	VERD	81	W2	PLANNED	-	-
V5	VERD	52	W2	PLANNED	-	-
V6a	VERD	20	W2	PLANNED	-	runs only if Neuronpedia lacks it
V6b	VERD	20	WF	PLANNED	-	-
V7	VERD	41	W2	PLANNED	-	-
DOC75	CHART	75	WF	PLANNED	-	avoidance-ratio relabel; must close before any report ships
```

## Open defects / notes

See the journal tail for anything recorded since the last handoff.
