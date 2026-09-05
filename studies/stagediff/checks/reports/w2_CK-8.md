CHECKER: CK-8 compute-liveness   WAVE: W2   VERDICT: PASS
EVIDENCE: launch→STATUS min / fit s / % in fit — C0a 25.1/1057/70 %, C0b 22.3/1049/78 %, C1 42.3/2142/84 %, C2 43.2/2138/83 %, C3 43.3/2153/83 %, C4 43.3/2162/83 %, C5 42.7/2150/84 %, C6 43.1/2165/84 % (all STATUS exit=0).
EVIDENCE: metrics.json started_utc after launch by 2.0–5.2 min on all 8; timing_s sums equal started→updated to < 5 s (no unaccounted idle).
EVIDENCE: deadline − launch − 10 min grace = 100/100/160/160/150/150/150/150 min, matching stagediff_launch.sh; max budget consumed 29 % (C3).
EVIDENCE: final heartbeat pid=none 0–5 s before each STATUS — every instance self-terminated at job exit.
EVIDENCE: pg audit "1 running, 19 reapers, 18 orphans, 0 reaper-less" at check time (the orphans are the known harmless ops item).
FLAG DETAIL: none.
FIX: none required.
(Explore subagent, 2026-09-05T04:58Z; saved verbatim, condensed.)
