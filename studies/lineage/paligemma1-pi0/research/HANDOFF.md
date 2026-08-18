# COPERNICUS HANDOFF — end of session 3

Written by `scripts/copernicus_session_end.sh` at 2026-08-18T20:17:13Z.
Commit: bbc7fee5c58e823490d899430b024cf8624ed9de on science/copernicus.

## Roster headline
```
ROSTER 45 arms — BANKED=22 · PARKED=6 · PLANNED=16 · UNLOCKED=1
```

## EXACT NEXT ACTION

PULL CO-X2's 28-LAYER RERUN. Stream: results/copernicus_x2s28b (r7i.4xlarge, 196 cells = 28 layers x 7 types, ~30 min/model, RSS ~85 GB of 128, 1400-min budget, reaper 2026-08-19T17:43). When 'STREAM COMPLETE' appears, score it on a GPU box: bash scripts/copernicus_launch.sh infra.aws_pg.jobs.copernicus_x2 copernicus_x2score28 g6e.2xlarge 300 "--manifest-sha256 92a8e8b1869a9b374fbd6850691b8528101049ed217cfa12261edf3e529a75bf --stage score --stage-s3 s3://pg-lineage-769063704696/results/copernicus_x2s28b/out --layers 0,1,2,...,27". WHY: the banked 7-layer X2 (results/copernicus_x2score2) is VOID-INSTRUMENT on all 7 types because a 7-point Spearman gives a zero-width N2 band; 28 points should fix it. If it does NOT (bands still degenerate), the statistic is not adjudicable by this null design and X2 should be closed VOID with that stated. Then point scripts/copernicus_rederive.py ARMS['X2'] at the new score prefix. That closes W-F. Session 4 = W-1 (M1, M2, M3, M5, X1b [UNLOCKED, 331 survivors @ copernicus_x1a2], X3, X5, X6a/b). STANDING NOTES: (1) an EventBridge reaper does NOT govern run_job.sh's in-instance 'timeout --signal=KILL' -- size --budget-min at launch (this killed CO-B1). (2) do not run scripts/copernicus_report.py by hand after a session end; it stales HANDOFF.md and trips the A3 gate. (3) results/copernicus_x2s28b's provenance stamp reads dirty=true from a stray untracked shell script; infra/ was clean.

## Open jobs
```
INSTANCE               TYPE           JOB              STATE         UPTIME  COST
i-06cc470c5986a2f49    r7i.4xlarge    copernicus_x2    running        2.08h  (set price)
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
B1	VERD	22+75	WF	BANKED	REFUTER-DID-NOT-FIRE-ON-(iii)-ALONE	results/copernicus_b1_score ((i) VOID pc-shortfall 26.9x; (iii) 44x Haar; (ii) not banked)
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
F2	VERD	item76	WF	PARKED	-	unlock: >=24 independent Q estimates (cleave_qcert_* has 4x3); gate needs m of 24
F3	VERD	15	-	PARKED	-	per-token class/position labels not banked; unlock = bank them alongside the e_U series
F4	CHART	49	WF	BANKED	-	results/copernicus_f4c (L9 dossier; mining note re-derived; L0 core energy 0.0007x Haar)
F5	VERD	item50	WF	BANKED	-	results/copernicus_f5d REFUTER-FIRED (rho 0.0017 inside shuffle band; n_models=2)
F6	VERD	item80	WF	BANKED	-	results/copernicus_f6b WORSE-THAN-MEAN (improvement -0.0415, CI excludes 0 negative side)
F7	CHART	43	WF	BANKED	-	results/copernicus_f7 (A killed at its killer; overshoot = 0.00045n over 0.00115n)
F8	CHART	62	WF	BANKED	-	results/copernicus_f8 (674 leads read 48 cells; 1967 leads write 23, all down_proj+o_proj)
F9	CHART	39	WF	BANKED	-	f93 frozen 0/5 3-class; f94 sensitivity: Qwen 118 modern-RL invisible to PPO-era markers
F10	CHART	51	WF	BANKED	-	results/copernicus_f10b (46/46 unlock verified; 46-225x chance, ordering is spike-count artifact; outlier-index cell carried)
X1a	CHART	40	WF	BANKED	-	results/copernicus_x1a2 (331/399 survive; X1b UNLOCKED)
X1b	VERD	40	W1	UNLOCKED	-	census; 331 survivors banked @ x1a2
X2	VERD	53+82	WF	BANKED	VOID-INSTRUMENT	results/copernicus_x2score2 (7/7 types: N2 band zero-width; 28-layer rerun @ copernicus_x2s28b in flight)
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
