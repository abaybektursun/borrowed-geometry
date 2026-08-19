# MENDEL — infrastructure operations log

Lifecycle, packaging, durability, spend. Kept OUT of the science journal per CLAUDE.md's
science/infrastructure separation. Readiness is not scientific progress; this file records only
what licenses a scientific test and where the evidence lives.

## Standing configuration

| item | value |
|---|---|
| launcher | `./infra/aws_pg/pg` (worktree `../ntm-frozen-gemma-mendel`, branch `science/mendel`) |
| AWS | profile `fuelos`, region `us-east-1`, explicit on every call |
| GPU type | `g6e.2xlarge` (L40S 48 GB) — house default; never p5/p4de |
| CPU type | `r7i.2xlarge --no-weights` |
| bucket | `s3://pg-lineage-769063704696` |
| poll surface | `out/metrics.json` ONLY — never `job.log` (multi-MB sync spam) |
| prefix rule | fresh S3 prefix per attempt; a re-used prefix serves the previous run's STATUS |
| pre-launch gate | `bash scripts/mendel_check.sh` must exit 0 |

## Control-plane venv

`.pgvenv` created in the worktree (boto3 1.43.74 + pyflakes). Not committed (`.gitignore:47`).
The `pg` wrapper resolves it from the worktree root.

## Ledger

`scripts/mendel_inventory.py` → `studies/lineage/paligemma1-pi0/research/mendel_ledger.json`.
49/49 surfaces verified: code surfaces by IMPORT (a grep hit proves a string is in a file, not
that the symbol resolves), S3 surfaces by list+count. Two thresholds were wrong on first pass and
were corrected against the bucket: `humboldt/banks` = 900 files (126 `core32`, 7 types × 18
layers); `shackleton_census_g2b/out/banks` = 36 files (`q_proj` ONLY × 18 × {core32, anti32}).

## Launch log

| utc | arm | prefix | type | instance | budget | outcome |
|---|---|---|---|---|---|---|
| 2026-08-19T17:10:53Z | G4 | `results/mendel_g4_v1` | g6e.2xlarge | — (never launched) | 150 min | FAILED at launch — `InsufficientInstanceCapacity` in every AZ. No instance, no S3 write, $0. Retried; 4 attempts at ~3 min spacing, capacity returned on the 4th. |
| 2026-08-19T17:22:38Z | G4 | `results/mendel_g4_v1` | g6e.2xlarge | `i-04b05ffd3226e25d2` | 150 min | OK — `STATUS exit=0`, 18.1 min wall (17:22:38Z→17:40:46Z), self-terminated, fleet empty. `verdict=REPRODUCED`, all 3 gates ok. |
| 2026-08-19T17:49:31Z | MN-1 stage 1 (backbone hops) | `results/mendel_mn1_backbone_v1` | r7i.2xlarge | `i-042a641b08a207bb4` | 180 min | OK — `pg run` exit 0, `STATUS exit=0`, 35.0 min wall (17:49:31Z→18:24:31Z), self-terminated, instance `terminated`. `verdict=INHERITED-BEYOND-TRAFFIC`; single gate `mn1_instrument_stable` ok, no void hops. Gated+stamped+shipped sha all `e2c92abe` (HEAD moved to `5d2c219f` under a concurrent session AFTER launch — stamp-per-attempt held). |
| 2026-08-19T17:59:06Z | MN-4 | `results/mendel_mn4_v1` | r7i.2xlarge | `i-008bbd97e138ab314` | 60 min | OK — `STATUS exit=0`, 91 s wall (17:59:10Z→18:00:41Z), self-terminated. `verdict=NO-REACH`, 126 cells, gate `mn4_map_not_mostly_censored` ok. Launch was HELD ~5 min on a dirty tree (see below); gate re-run on the shipped tree. |
| 2026-08-19T18:16:29Z | MN-6 | `results/mendel_mn6_v1` | r7i.2xlarge | `i-0c4f0253a4b4f32ea` | 120 min | OK — `STATUS exit=0`, 27.3 min wall (18:16:29Z→18:43:54Z, elapsed 1640 s), self-terminated. Gate exit 0 and stamp both at `9df8ae05`, `dirty=false`; gated sha == launched sha. `verdict=LORA-RESPECTS-CORE`, 40 adapters used / 1 skipped, 4320 cells, both gates ok. HF census hit 256 repos over 145 owners, no 401/403. |
| 2026-08-19T18:48:04Z | MN-8 | `results/mendel_mn8_v1` | r7i.2xlarge | `i-04ad18a32fd37bce0` | 90 min | OK — `pg run` exit 0, `STATUS exit=0`, 91 s wall (18:48:08Z→18:49:39Z), self-terminated, instance `terminated`, fleet clear of MN-8. Gate exit 0 and stamp both at `b9a8bd30`, `dirty=false`; gated sha == launched sha == metrics `provenance.commit_sha`. `verdict=AMBIGUOUS`, 126 cells, 5/6 statistics present (`topsigma_leverage` absent), `mn8_statistics_share_one_ordering` ok=false, `mn8_l0_dead_entries_are_layer_unique` ok=true. Neither watched AssertionError fired. |

## Defects found in shared infrastructure

**Cross-program stamp defect (found 2026-08-19, fixed in `scripts/mendel_stamp.py` only).**
`_git()` returned `stdout.strip()`, and `git status --porcelain` prefixes an unstaged
modification with a leading space (`" M path"`). Stripping the whole blob eats that space on the
FIRST line only, so the `ln[3:]` slice truncates exactly one filename by one character
(`"nfra/pg/..."`). Reproducible. Cosmetic — it does not affect `commit_sha` or the `dirty` flag —
but a provenance record that misspells a file is worse than useless.

`scripts/{darwin,copernicus,humboldt,mercator}_stamp.py` all carry it. NOT fixed here: they belong
to other programs' branches and editing them from this worktree is out of lane. Raise on their
next touch.

## Provenance guard

`mendel_core.provenance()` refuses a stamp whose `program` key is not `"mendel"`. Without it, a
job launched without stamping would read whichever sibling provenance file
`humboldt_core.provenance()` finds first and label every atlas row with HUMBOLDT's sha
(`b73c2a79`, branch `science/humboldt`, 2026-08-12) — well-formed rows pointing at the wrong code.
`infra/pg/mendel_provenance.json` is gitignored: committing it would change the tree the stamp
certifies.

**The worktree is shared and HEAD moves under a launch (observed 2026-08-19, G4).** A concurrent
session committed to `science/mendel` during the ~11 min capacity-retry window, so the gate
(`mendel_check.sh`, exit 0) ran at `5bbfb2cd` while the job shipped `f8bbed21` — the stamp is
re-taken per attempt, so it recorded the launched tree correctly and the run is honestly labelled.
It was gate-covered only by luck: `git diff 5bbfb2cd f8bbed21` touched MN-1 transport, its tests,
and a journal doc, leaving `mendel_g4_preflight.py` and `mendel_core.py` byte-identical. A retry
loop must therefore re-stamp before EVERY attempt (it does) and the launched sha must be diffed
against the gated sha before the result is trusted. Do not assume the pre-launch gate covers the
tree that actually shipped.

**Same race, caught the other way (2026-08-19, MN-4).** At 17:54Z the tree was dirty with exactly
two untracked files — `infra/aws_pg/jobs/mendel_mn4_tstar.py` and `tests/test_mendel_mn4_job.py`,
written 51 s and 85 s *after* the HEAD commit `24d651d8` ("MENDEL MN-4"). The science had been
committed and the transport had not. **Launching then would have shipped them anyway**:
`pg.package_code()` tars the *working tree*'s `infra/` dir, not `git archive`, so untracked files
ride along — the run would have produced correct numbers under a `dirty=true` stamp naming no
commit that contains the code that produced them. The launch was held instead; the sibling session
committed `b4146f5e` at 17:58:40Z (126 tests, both files in), the gate was re-run on the new HEAD,
and the stamp went out `dirty=false` with gated sha == launched sha. Rule: on a dirty tree, hold
and re-gate — never lean on the fact that the tarball would have carried the file.
