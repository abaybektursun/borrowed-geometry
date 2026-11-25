CHECKER: CK-8 compute-liveness   WAVE: W1   VERDICT: PASS
EVIDENCE: pg audit: "3 running, 28 reapers, 25 orphans, 0 reaper-less" — all live instances carry reapers; the orphans are the known harmless ops item.
EVIDENCE: w1/bat-C{0,1}/2/STATUS LastModified 02:32:43Z / 02:34:24Z (exit=0) vs launches 02:25:55Z / 02:26:05Z; both instances gone within ~4 min of STATUS (zero idle-after-STATUS).
EVIDENCE: pg ps: bat-C2 0.09 h, preflight/3 0.42 h at 02:38:39Z; heartbeats at 02:37Z (preflight cpu_seconds advancing, fit_ckpt.pt written 02:35:46Z).
EVIDENCE: metrics.json started_utc/updated_utc after each launch (C0 02:28:13Z, C1 02:30:19Z, preflight/3 02:15:10Z) — no stale carry-over from attempt /1.
EVIDENCE: budgets reproduced from deadline−launch: 55/65/65 min (C0/C1/C2), 160 min (preflight/3) = budget + 10 min grace.
FLAG DETAIL: None — preflight/3 metrics.json not rewritten since 02:16:29Z while its heartbeat advances (expected during the fit).
FIX: No action required; optionally prune the orphan reaper schedules in a maintenance pass (operations item).
(Explore subagent, 2026-09-05T02:41Z; saved verbatim, condensed.)
