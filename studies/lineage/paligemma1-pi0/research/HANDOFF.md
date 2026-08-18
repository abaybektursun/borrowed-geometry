# COPERNICUS HANDOFF — end of session 2

Written by `scripts/copernicus_session_end.sh` at 2026-08-18T01:22:36Z.
Commit: da2dd8167d4368459804b9a5bf7985f60945aabd on science/copernicus.

## Roster headline
```
ROSTER 45 arms — BANKED=12 · PARKED=5 · PLANNED=27 · RUNNING=1
```

## EXACT NEXT ACTION

PULL CO-B1's verdict first (results/copernicus_b1, LOO 9/24 at ~12 min/fold, 420-min budget; saves after every fold, so the jackknife instrument survives even if the half-split and subsample curve are reaped). Then W-F remainder: F2/F6/X2 have inputs but need a statistic bound to its artifact before they can be written honestly; B5/V6b/F3/X4 are parked with unlocks. Session 3 is W-1 (M1, M2, M3, M5, X1b, X3, X5, X6a/b).

## Open jobs
```
INSTANCE               TYPE           JOB              STATE         UPTIME  COST
i-0e218c455b2657c8e    r7i.2xlarge    copernicus_b1    running        3.00h  (set price)
i-027a24bf9323a93e9    r7i.2xlarge    darwin_w0_census running        1.20h  (set price)
```
(in-flight COPERNICUS instances: 1)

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
A1r	PRIM	27+87	W0	BANKED	AMBIGUOUS	results/copernicus_a1r2 (dec k=4; equal-k non-adjudicating; small-k FIRES)
A2	PRIM	86	W0	BANKED	MECHANISM-CLEAN	results/copernicus_a2_score4 (lr ladder only; noise COVERAGE-IMPOSSIBLE)
A2n	PRIM	86	W0	BANKED	COVERAGE-IMPOSSIBLE	results/copernicus_a2n_score (bracketing arms fail the v-hat gate)
B1	VERD	22+75	WF	RUNNING	-	results/copernicus_b1
B2	VERD	23	WF	BANKED	REFUTER-DID-NOT-FIRE	results/copernicus_b2b4 (cos2 0.2265 vs Haar 0.0166, ~14x)
B3	RIDE	24	W0	BANKED	REFUTER-FIRED	results/copernicus_a2_score4 (depth uniform: 8/16 all seeds)
B4	VERD	25	WF	BANKED	REFUTER-DID-NOT-FIRE	results/copernicus_b2b4 (cos2 0.0214, ~1.26x Haar; weaker than L17 as predicted)
B5	VERD	77	-	PARKED	-	PRAGNANZ banked only K16; no rank-32 endpoint object exists
B6	VERD	61	WF	BANKED	REFUTER-FIRED	results/copernicus_b6 (CHANGED: cos2 0.0154 at the Haar floor; self-band 0.905-0.930)
M1	VERD	28	W1	PLANNED	-	-
M2	VERD	31	W1	PLANNED	-	-
M3	VERD	16	W1	PLANNED	-	-
M4	VERD	54	WF	BANKED	REFUTER-FIRED	results/copernicus_m4c (numbers = m4b; label corrected to §6.3)
M4r	RIDE	63	-	PARKED	-	DEFERRED-with-unlock: M4 runs from banked data, no SGD run
M5	VERD	78	W1	PLANNED	-	-
F1	VERD	74	WF	BANKED	REFUTER-FIRED	results/copernicus_f1
F2	VERD	76	WF	PLANNED	-	QUORUM has per_donor/aggregate but no agreement-vs-pool curve
F3	VERD	15	-	PARKED	-	per-token class/position labels not banked; unlock = bank them alongside the e_U series
F4	CHART	49	WF	PLANNED	-	-
F5	VERD	50	WF	PLANNED	-	-
F6	VERD	80	WF	PLANNED	-	179 plenum prefixes; needs M-C1 feature set bound
F7	CHART	43	WF	PLANNED	-	M-6 precondition VOID-INSTRUMENT, carried
F8	CHART	62	RES	PLANNED	-	-
F9	CHART	39	WF	PLANNED	-	-
F10	CHART	51	WF	PLANNED	-	unlock VERIFIED (recensus6 banks, 196 eigvec objects); needs M-9a stat defs
X1a	CHART	40	WF	PLANNED	-	shape validation
X1b	VERD	40	W1	PLANNED	-	census; runs iff >=12 repos survive X1a
X2	VERD	53+82	WF	PLANNED	-	recensus6 Llama banks exist; needs a Llama delta cloud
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
V6b	VERD	20	-	PARKED	-	no J-lens vectors exist in the bucket
V7	VERD	41	W2	PLANNED	-	-
DOC75	CHART	75	WF	BANKED	CLOSED	no avoidance-ratio row ships; audited by grep, journaled
```

## Open defects / notes

See the journal tail for anything recorded since the last handoff.
