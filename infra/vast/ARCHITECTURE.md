# SHACKLETON vast.ai ops architecture (formalized 2026-08-17, post-D14)

## Design principle

**Detection is progress- and liveness-based, never time-based.** Universal detectors
are size-independent, so they apply unchanged to a 21-second anchor measurement and a
multi-hour training run. Anything size-dependent (runtime ceilings, load backstops) is
declared per-rental in its manifest `watch` block — never a global constant. Deadlines
are last-resort backstops that should never fire; when one does, that is itself a
defect to investigate. Silence is made impossible: every layer emits heartbeats, so
"no news" always means "verified healthy," never "nobody looked" (D14's lesson).

## The three layers

| layer | lives | detects | acts |
|---|---|---|---|
| 1. instance traps | inside the rental (`lifecycle.sh`) | its own exit, any code | uploads timings+log, self-destroys (piped confirm + label fallback) |
| 2. watchdog daemon | operator side (`python3 -u watchdog.py`, persistent — `-u` is REQUIRED: buffered stdout silently starves layer 3) | see signal table | destroys immediately, emits EVENT/WARN/ACTION lines |
| 3. session monitor | Claude session (Monitor over the daemon's stdout) | every daemon line | wakes the operator; anomalies acted on within one poll |

Layer 2 is the authority; layer 1 is the fast path; layer 3 is the human/agent loop.

## Signal table (layer 2, polled every 60s)

| phase | signal | healthy | anomaly → response |
|---|---|---|---|
| loading | `status_msg` (docker pull progress) fingerprint | changes between polls | identical 5 polls → STALL-WARN; 10 → destroy |
| running | S3 `job_live.log` age (streamer uploads every 60s) | < 4 min | > 4 min → WARN; > 8 min → destroy |
| any | `job.log` on S3 without `_rental_complete.json` | absent | present → lifecycle died → destroy + FAILED event |
| any | `_rental_complete.json` | terminal | destroy-if-alive + DONE event + ledger reconcile |
| any | instance vanished with no S3 traces | never | EVENT gone-without-markers → investigate |
| declared | manifest `watch.max_billed_h` / `watch.load_backstop_min` | under | exceeded → destroy (backstop; firing = defect) |

## Manifest `watch` block (size-dependent bounds live with the job)

```json
"watch": {"max_billed_h": 6, "load_backstop_min": 90}
```
Absent fields mean "no ceiling" — the universal liveness detectors alone govern.
Authors set them from the job's own scale (e.g. V2b long-horizon declares hours;
a V1 sweep declares none and is covered by liveness).

## Provenance of every rental

Rent-time: manifest banked to `results/shackleton_<rental>/manifest.json` (what runs is
what's banked, D11); ECR token minted fresh; offer terms into `shackleton_spend.json`.
Run-time: `timings.tsv` (per-step stamps), `job_live.log` (60s stream), per-cell
`_done.json` markers with sha256s. Terminal: `job.log`, `_rental_complete.json`,
invoice-category reconcile (`controller.py ledger`) with `unbilled_loading_hours`
cross-check.

## Failure history that shaped this (defect ledger D1–D14)

D8 driver mismatch (fail-fast worked), D9 interactive destroy prompt (both auto-kill
layers no-oped), D11 manifests baked in images, D14 change-only watcher silent through
a 14-hour loading wedge. Each response above maps to one of these.
