# INSTRUMENTS E1 and E3 runs, 2026-11-03 (operations record; science in `studies/instruments/`)

| stage | instance | type | launched (UTC) | prefix | budget | reaper | tag |
|---|---|---|---|---|---|---|---|
| E3 capture (T_15, 353 poles, 17,650 captures) | `i-0fc3d37e65324181e` | g6e.4xlarge (2xlarge and xlarge had no capacity) | 2026-11-03T22:00:35Z | `results/instruments/e3/1` | 90 min | `pg-reap-…` at 23:40:34Z | `instruments-freeze-1b` |
| E1 replacement values (T_15, 56 pairs, 150 cases) | `i-01621d9517d023799` | g6e.4xlarge (same) | 2026-11-03T22:03:42Z | `results/instruments/e1/1` | 150 min | at 2026-11-04T00:43:41Z | `instruments-freeze-1a` |

Launched from `../interp_research-reuse` (fast-forwarded to main `f676b7a67`; its `.pgvenv`), `--no-weights` (the checkpoint is fetched in-job). Items uploaded first: `e3_items.json` (sha256 `5914e374ab73558d…`) to `results/instruments/e3/inputs/`, `e1_items.json` (`21b132a08479ca6e…`) to `results/instruments/inputs/`. The E1 steps file names the corpus under `results/mdl/neurons/w1/q4b/1/out/corpus/corpus` and E3's under `results/neurons/w1/q4b/1/out/corpus/corpus`; both objects exist (81,702,089 bytes each, one a copy of the other; 20 and 97 earlier steps files use one or the other). Watches running in the background (`pg watch <prefix> --instance <id>`); `metrics.json` polled, never `job.log`. Reapers to be deleted after each confirmed termination; `pg audit` at the end.

2026-11-03 22:12Z: E3 STATUS exit=0 after 518 s; instance shutting down at 22:15Z; orphan reaper `pg-reap-i-0fc3d37e65324181e` deleted; `pg audit`: 1 running (E1), 1 reaper, clean. E3 billed time about 0.15 h on a g6e.4xlarge.
