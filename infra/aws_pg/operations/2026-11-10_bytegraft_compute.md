# BYTEGRAFT compute, 2026-11-10: stay on AWS, the G quota as fixed, and the tally of instance-hours and API dollars

Scope: infrastructure and cost only (CLAUDE.md Process 6). The owner's words behind the decision are `studies/bytegraft/HANDOFF.md` §2,
numbers 10 and 11 (2026-11-10): AWS is free while the promotional credits last; Vast.ai would be paid from the owner's own money and is
worth it only if it does what AWS cannot; quota increases are hard to get and tickets are open.

## The decision (the coordinator's, 2026-11-10)

- Stay on AWS, on the credits.
- The quota "Running On-Demand G and VT instances" (`L-DB2E81BA`, us-east-1) is 32 vCPUs (`2026-11-10_g_quota.md`) and is treated as
  fixed. The owner has open tickets; file nothing.
- Prefer g6e.2xlarge (8 vCPUs, 64 GB host memory) where host memory allows: four run at once against two g6e.4xlarge. A job that loads
  S, F and O at once still asks for g6e.4xlarge first (`HANDOFF.md` §8: GPU test run 1 was killed by host memory on a g6e.2xlarge).
- A warm instance that holds the models and serves many small jobs is planned, not built.

## Instance-hours by run

Method (`2026-11-10_bytegraft_tally.py`, inputs and command in its docstring): one row per S3 prefix under
`s3://pg-lineage-769063704696/results/bytegraft/` that holds a `heartbeat.jsonl` (150 prefixes, every one, read 2026-11-12 16:06Z;
the reads of 2026-11-12 04:05Z, 00:31Z, 2026-11-11 23:00Z, 20:45Z, 19:55Z, 19:31Z, 18:36Z, 17:24Z, 15:27Z, 13:08Z, 11:00Z, 08:44Z,
07:32Z, 05:59Z, 04:58Z,
02:45Z and
2026-11-10
19:55Z had 133, 131, 129, 126, 125, 125, 123,
121, 119, 118, 117, 115, 114, 112, 111, 110 and 97). Start: the first heartbeat line. End: the S3 time of STATUS, or the last
heartbeat line
where there is no STATUS. Not counted: boot before the first heartbeat and shutdown after STATUS (about a minute each per run,
assumed), and any launch that never wrote a heartbeat. One prefix is one instance. Instance types are not in the heartbeat, STATUS or
`args.json`; the types of the new runs below come from `studies/bytegraft/JOURNAL.md`. `lease/1` was three t3.large
(`2026-11-07_lease.md`). The first read's other 96 rows came out the same on the second read; the second read's 110 rows came out
the same on the third, the third read's 111 rows the same on the fourth, the fourth read's 112 rows the same on the fifth, the
fifth read's 114 rows the same on the sixth, the sixth read's 115 rows the same on the seventh, the seventh read's 117 rows the
same on the eighth, the eighth read's 118 rows the same on the ninth, the ninth read's 119 rows the same on the tenth, the tenth read's
121 rows the same on the eleventh, the eleventh read's 123 rows the same on the twelfth except `join/diff_3h`, running at both, and
the twelfth read's 125 rows the
same on the thirteenth except `join/diff_3h`, which ended in between, and the thirteenth read's 125 rows the same on the fourteenth,
and the fourteenth read's 126 rows the same on the fifteenth, and the fifteenth read's 129 rows the same on the sixteenth, and the
sixteenth read's 131 rows the same on the seventeenth, and the seventeenth read's 133 rows the same on the eighteenth
(the "All runs" table below, compared line by line).

**Total: 108.77 instance-hours over 150 runs** (two running at the eighteenth read: `bench/wire_3c_pythia`, 2.00 h to its last
heartbeat at 16:05:58Z, and `bench/wire_3d_pythia`, 1.00 h to its last heartbeat at 16:06:12Z). The 150 rows rounded to two places
sum to 108.72; unrounded they sum to 108.7675, which the script prints as 108.77. **Phase 2 (runs that started on or after
2026-11-10 19:00Z): 37.08 instance-hours over 55 runs**: `probe/letters_1` 0.35
(finished at the first read), `pointer/pointer_1` 0.85 (running at the first read, 0.32 then) and the 53 new runs 35.88 (the parts are
rounded separately). Since 2026-11-09 UTC: 90.68 over 104 runs; before: 18.09.
By first path part: smoke 32.20, explore 28.55, bench 19.85, join 9.93, gpu_smoke 5.21, select 1.77, o_transfer 1.55, pointer 1.29,
lease 1.26, look2 1.11, bake 1.10, route 0.96, connector 0.75, olora 0.70, r1 0.70, pair 0.50, probe 0.35, tails 0.31, heads 0.21,
rand 0.19, chain 0.19, bank 0.08.
The seventeen runs since the seventeenth read add 16.56 (unrounded sum of their rows; 92.20 plus 16.56 is 108.76 against the
script's 108.77 because the parts are rounded separately).
`bank/jeopardy_1` ran on a CPU instance (m7i.large); it is counted as one instance-hour per hour like the GPU runs.

Outside the tally: the CPU seeding job for `dist_1` (`infra/aws_pg/seed_launch_cpu.sh`, `SEED_TAG=dist_1`; instance
`i-0b90df3db146d55c2`, m7g.medium) writes to `s3://pg-lineage-769063704696/seed/dist_1/{seed.log,DONE}`, not under
`results/bytegraft/`, and has no heartbeat. Launched about 09:36:35Z (its reaper `pg-reap-i-0b90df3db146d55c2`, which the launcher
sets at launch plus 6 h 10 min, is at 15:46:35Z and was created 09:36:35Z; `aws scheduler get-schedule`, read-only, 11:00Z; EC2 no
longer lists the instance at 11:00Z); DONE written 09:40:28Z (S3 time); then the instance shuts itself down
(`seed_weights_cpu.sh:20`, shutdown behaviour terminate). Launch to DONE: 0.06 instance-hours.
A second CPU seeding job copied the public model `EleutherAI/pythia-1.4b` into the weight cache
(`weights/hf/hub/models--EleutherAI--pythia-1.4b/`, `model.safetensors` 2,930,002,184 bytes, S3 times 12:19:12Z to 12:19:13Z,
2026-11-12; `aws s3 ls`, 16:07Z). It writes to `s3://pg-lineage-769063704696/seed/pythia_1b4/{seed.log,DONE}`, so its `SEED_TAG`
was `pythia_1b4` (`seed_launch_cpu.sh:17`), and it is counted the same way. Times from `aws s3api list-object-versions` on
`seed/pythia_1b4/` (metadata only, 16:07Z; the log was not opened): a delete marker on DONE at 12:18:10Z, which the launcher writes
before `run-instances` (`seed_launch_cpu.sh:29`); the first of five stored versions of `seed.log` at 12:18:24Z; DONE at 12:19:29Z;
the last version of `seed.log` at 12:19:30Z (the exit trap's upload). The reaper `pg-reap-i-0d79bc125380077f3` was created 12:18:12Z
and is set for 18:28:11Z, launch plus 6 h 10 min as the CPU launcher sets it (`aws scheduler get-schedule`, read-only, 16:07Z); it is
taken to be this job's reaper from those two times. EC2 no longer lists `i-0d79bc125380077f3` at 16:07Z, so its type is not
recorded by EC2; the launcher starts only m7g.medium (`seed_launch_cpu.sh:32`). Launch to DONE: 77 seconds from the reaper's
creation, 79 from the delete marker; 0.02 instance-hours either way. With both seeding jobs: 108.85 over 152 runs (eighteenth read).
With the first only: 92.26 over 134 runs
(seventeenth read; 90.69 over 132 at the sixteenth; 89.87 over 130 at the fifteenth; 88.34 over 127 at the fourteenth; 87.95 over 126
at the thirteenth; 87.65 over 126
at the twelfth; 86.53 over 124 at
the eleventh; 85.94 over 122 at
the tenth; 84.11 over 120 at the
ninth, 82.98 over 119 at the
eighth, 81.97 over 118 at the seventh).
The weight cache now holds four snapshots of `allenai/OLMo-2-0425-1B` (23.8 GB: `main` 5,949,386,929 bytes, each earlier one
5,949,374,037; `aws s3 ls --summarize`, 11:00Z); a job needing `main` alone names its snapshot path in `--weights`
(`studies/bytegraft/NOTES_join.md` on `research/bytegraft-tails`, "Which snapshots a job syncs").

**Ceilings** (`HANDOFF.md` §2): about 118.26 of 200 billed instance-hours at the nineteenth read (2026-11-13 00:27Z, below); at the eighteenth read 108.85 of 200 billed instance-hours (108.77 in the tally plus the two seeding jobs, 0.06 and 0.02;
the tally holds 3.00 h so far of the two runs running at the eighteenth read) (approved 2026-11-05
for the first set of rounds), before boot
and shutdown; API $4.36 against the soft ceiling of $400 and the hard ceiling of $600 (2026-11-08).

### Runs since the first read

| prefix under `results/bytegraft/` | instance type | first heartbeat (UTC) | last heartbeat (UTC) | STATUS time (UTC) | STATUS | hours |
|---|---|---|---|---|---|---|
| `pointer/pointer_1` | g6e.4xlarge | 11-10 19:35:46 | 11-10 20:26:40 | 11-10 20:26:44 | `exit=0` | 0.85 |
| `rand/rand_1` | g6e.4xlarge | 11-10 20:57:33 | 11-10 21:09:01 | 11-10 21:09:05 | `exit=0` | 0.19 |
| `connector/connector_1` | g6e.2xlarge | 11-10 21:34:18 | 11-10 21:57:25 | 11-10 21:57:29 | `exit=0` | 0.39 |
| `tails/tails_1` | g6e.4xlarge | 11-10 22:00:07 | 11-10 22:07:16 | 11-10 22:07:20 | `exit=1` | 0.12 |
| `pointer/pointer_2` | g6e.4xlarge | 11-10 22:13:12 | 11-10 22:39:36 | 11-10 22:39:40 | `exit=0` | 0.44 |
| `tails/tails_2` | g6e.4xlarge | 11-10 22:26:49 | 11-10 22:38:24 | 11-10 22:38:28 | `exit=0` | 0.19 |
| `connector/connector_o_1` | g6e.4xlarge | 11-10 22:52:48 | 11-10 23:14:37 | 11-10 23:14:41 | `exit=0` | 0.36 |
| `bench/bench_1` | g6e.2xlarge | 11-10 23:19:16 | 11-11 00:35:58 | 11-11 00:36:02 | `exit=0` | 1.28 |
| `heads/heads_1` | g6e.2xlarge | 11-10 23:34:59 | 11-10 23:47:48 | 11-10 23:47:51 | `exit=0` | 0.21 |
| `join/join_1` | g6e.2xlarge | 11-11 00:25:58 | 11-11 00:52:28 | 11-11 00:52:32 | `exit=0` | 0.44 |
| `join/join_2` | g6e.2xlarge | 11-11 01:39:58 | 11-11 02:10:19 | 11-11 02:10:23 | `exit=0` | 0.51 |
| `olora/olora_1` | not recorded | 11-11 01:55:58 | 11-11 02:00:36 | 11-11 02:00:40 | `exit=1` | 0.08 |
| `olora/olora_2` | g6e.2xlarge | 11-11 02:05:09 | 11-11 02:42:38 | 11-11 02:42:42 | `exit=0` | 0.63 |
| `bench/bench_2` | not recorded | 11-11 02:14:20 | 11-11 02:29:51 | 11-11 02:29:55 | `exit=0` | 0.26 |
| `join/join_3` | g6e.2xlarge | 11-11 04:03:42 | 11-11 04:45:51 | 11-11 04:45:55 | `exit=0` | 0.70 |
| `join/join_4` | g6e.2xlarge | 11-11 05:20:24 | 11-11 05:50:28 | 11-11 05:50:32 | `exit=0` | 0.50 |
| `bank/jeopardy_1` | m7i.large (CPU) | 11-11 06:32:18 | 11-11 06:36:51 | 11-11 06:36:55 | `exit=0` | 0.08 |
| `pair/pair_1` | g6e.2xlarge | 11-11 06:53:40 | 11-11 07:23:29 | 11-11 07:23:32 | `exit=0` | 0.50 |
| `bench/bench_3` | g6e.2xlarge | 11-11 07:53:36 | 11-11 08:26:09 | 11-11 08:26:13 | `exit=0` | 0.54 |
| `join/dist_1` | g6e.2xlarge | 11-11 09:43:07 | 11-11 10:52:10 | 11-11 10:52:14 | `exit=0` | 1.15 |
| `join/srows_1` | g6e.2xlarge | 11-11 09:43:11 | 11-11 10:09:49 | 11-11 10:09:52 | `exit=0` | 0.44 |
| `join/map_1` | g6e.2xlarge | 11-11 11:56:35 | 11-11 12:57:15 | 11-11 12:57:20 | `exit=0` | 1.01 |
| `join/diff_1` | g6e.2xlarge | 11-11 14:11:32 | 11-11 15:19:13 | 11-11 15:19:17 | `exit=0` | 1.13 |
| `join/diff_2a` | g6e.2xlarge | 11-11 16:17:35 | 11-11 17:15:17 | 11-11 17:15:21 | `exit=0` | 0.96 |
| `join/diff_2b` | g6e.4xlarge | 11-11 16:20:08 | 11-11 17:12:02 | 11-11 17:12:06 | `exit=0` | 0.87 |
| `join/diff_3m` | g6e.2xlarge | 11-11 17:53:01 | 11-11 18:27:52 | 11-11 18:27:56 | `exit=0` | 0.58 |
| `join/diff_3h` | g6e.2xlarge | 11-11 18:35:22 | 11-11 19:49:35 | 11-11 19:49:39 | `exit=0` | 1.24 |
| `chain/chain_1` | g6e.2xlarge | 11-11 19:08:28 | 11-11 19:11:06 | 11-11 19:11:10 | `exit=1` | 0.04 |
| `chain/chain_2` | g6e.4xlarge | 11-11 19:17:51 | 11-11 19:26:25 | 11-11 19:26:29 | `exit=0` | 0.14 |
| `join/diff_4` | g6e.4xlarge | 11-11 20:16:55 | 11-11 20:39:53 | 11-11 20:39:56 | `exit=0` | 0.38 |
| `bench/select_1` | g6e.2xlarge | 11-11 21:38:14 | 11-11 22:19:39 | 11-11 22:19:43 | `exit=0` | 0.69 |
| `select/select_1_final_a` | g6e.4xlarge | 11-11 22:25:54 | 11-11 22:53:37 | 11-11 22:53:41 | `exit=0` | 0.46 |
| `select/select_1_final_b` | g6e.4xlarge | 11-11 22:27:41 | 11-11 22:50:10 | 11-11 22:50:14 | `exit=0` | 0.38 |
| `bench/select_2` | g6e.4xlarge | 11-11 23:36:00 | 11-11 23:53:30 | 11-11 23:53:34 | `exit=0` | 0.29 |
| `select/select_2_final` | g6e.2xlarge | 11-11 23:54:11 | 11-12 00:26:15 | 11-12 00:26:19 | `exit=0` | 0.54 |
| `bench/select_3` | g6e.2xlarge | 11-12 02:20:20 | 11-12 03:30:55 | 11-12 03:30:59 | `exit=0` | 1.18 |
| `select/select_3_final` | g6e.2xlarge | 11-12 03:31:51 | 11-12 03:55:16 | 11-12 03:55:20 | `exit=0` | 0.39 |
| `route/route_1` | not recorded | 11-12 05:43:29 | 11-12 06:41:14 | 11-12 06:41:18 | `exit=0` | 0.96 |
| `bench/wire_1_main` | not recorded | 11-12 07:06:30 | 11-12 07:16:20 | 11-12 07:16:24 | `exit=1` | 0.17 |
| `bench/wire_1b_main` | not recorded | 11-12 07:26:13 | 11-12 08:11:52 | 11-12 08:11:56 | `exit=0` | 0.76 |
| `bench/wire_2_h` | not recorded | 11-12 07:32:30 | 11-12 09:00:45 | 11-12 09:00:49 | `exit=0` | 1.47 |
| `bench/wire_2b_h` | not recorded | 11-12 07:49:31 | 11-12 08:29:36 | 11-12 08:29:40 | `exit=0` | 0.67 |
| `bench/wire_2c_h` | not recorded | 11-12 08:30:13 | 11-12 10:12:42 | 11-12 10:12:46 | `exit=0` | 1.71 |
| `bench/wire_2d_h` | not recorded | 11-12 09:00:44 | 11-12 09:43:44 | 11-12 09:43:48 | `exit=0` | 0.72 |
| `bench/wire_2f_h` | not recorded | 11-12 09:52:26 | 11-12 11:39:55 | 11-12 11:39:59 | `exit=0` | 1.79 |
| `bench/wire_2e_h` | not recorded | 11-12 10:14:36 | 11-12 11:36:00 | 11-12 11:36:04 | `exit=0` | 1.36 |
| `bench/wire_2g_h` | not recorded | 11-12 10:59:06 | 11-12 12:02:21 | 11-12 12:02:25 | `exit=0` | 1.06 |
| `bench/wire_2h_h` | not recorded | 11-12 11:32:01 | 11-12 12:19:56 | 11-12 12:20:00 | `exit=0` | 0.80 |
| `bench/wire_2i_h` | not recorded | 11-12 12:12:39 | 11-12 13:33:01 | 11-12 13:33:05 | `exit=0` | 1.34 |
| `bench/wire_3_pythia` | not recorded | 11-12 13:08:29 | 11-12 13:19:21 | 11-12 13:19:25 | `exit=1` | 0.18 |
| `bench/wire_3b_pythia` | not recorded | 11-12 13:36:42 | 11-12 13:51:42 | 11-12 13:51:46 | `exit=1` | 0.25 |
| `bench/wire_3c_pythia` | g6e.2xlarge | 11-12 14:05:55 | 11-12 16:05:58 | running at the read | none | 2.00 |
| `bench/wire_2j_h` | not recorded | 11-12 14:17:51 | 11-12 14:37:18 | 11-12 14:37:22 | `exit=1` | 0.33 |
| `bench/wire_3d_pythia` | g6e.4xlarge | 11-12 15:06:10 | 11-12 16:06:12 | running at the read | none | 1.00 |

`join_3`'s type and launch time come from EC2 (`aws ec2 describe-instances --instance-ids i-05568604a2740d75b`, read-only, 04:59Z:
g6e.2xlarge, launched 04:03:11Z, terminated); `join_4`'s likewise (`--instance-ids i-0b6db3fb6a1cfb3e9`, 06:00Z: g6e.2xlarge,
launched 05:19:54Z, terminated); `jeopardy_1`'s and `pair_1`'s likewise (`--instance-ids i-0674d92fc996a39d8
i-01937378bae492899`, 07:32Z: m7i.large, launched 06:31:43Z; g6e.2xlarge, launched 06:52:55Z; both terminated); `bench_3`'s
likewise (`--instance-ids i-08036415cf07cb6e9`, 08:44Z: g6e.2xlarge, launched 07:52:56Z, terminated); `dist_1`'s and `srows_1`'s
likewise (`--instance-ids i-097b4901c623e88b0 i-007e26cb5a2ba55b7`, 11:00Z: g6e.2xlarge, launched 09:42:31Z; g6e.2xlarge, launched
09:42:38Z; both terminated); `map_1`'s likewise (`--instance-ids i-00bca503a2da62dec`, 13:07Z: g6e.2xlarge, launched
11:55:45Z, terminated; the record holds no termination time, `StateTransitionReason` "User initiated"; launch to STATUS is 1.03
instance-hours, of which the tally counts the 1.01 from the first heartbeat); `diff_1`'s likewise (`--instance-ids
i-02a8204af420885d7`, 15:27Z: g6e.2xlarge, launched 14:10:50Z, terminated, no termination time in the record; launch to STATUS 1.14
instance-hours, the tally 1.13); `diff_2a`'s and `diff_2b`'s likewise (`--instance-ids i-03436e139adfb57d4 i-0c7448074039020c5`,
read-only: g6e.2xlarge, launched 16:16:39Z; g6e.4xlarge, launched 16:18:30Z; both terminated by 17:28Z, no termination time in
the record; launch to STATUS 0.98 and 0.89 instance-hours, the tally 0.96 and 0.87; `diff_2b`'s hour is a g6e.4xlarge hour, 16 vCPUs);
`diff_3m`'s likewise (`--instance-ids i-0dda763a078e9bc38`, read-only: g6e.2xlarge, launched 17:52:22Z, shutting down then
terminated; launch to STATUS 0.59 instance-hours, the tally 0.58); `diff_3h`'s instance `i-04ecee212db1df94c`, g6e.2xlarge, launched
18:34:32Z, running at 18:36Z and at 19:31Z, shutting down at 19:57Z; launch to STATUS 1.25 instance-hours (75 minutes,
against the plan's 53 for the decodes: the decodes took 54, the map fits 6, start and loading about 15), the tally 1.24; `chain_1`'s
(`i-06fa61be3b6dc7c0f`, g6e.2xlarge, launched 19:07:54Z,
terminated) exited 1 at start without entering its environment, a launcher fault removed in `9afe8ae54`; `chain_2`'s
(`i-02952bd929eba9f73`, g6e.4xlarge, launched 19:17:04Z; launch to STATUS 0.16 instance-hours, the tally 0.14); `diff_4`'s
(`i-05ca0b9ba1324c0b9`, g6e.4xlarge, launched 20:16:12Z, terminated by 20:47Z; launch to STATUS 0.40 instance-hours, the tally 0.38);
`select_1`'s scoring service (`i-05a3e4687e4ae2d35`, g6e.2xlarge, launched 21:37:36Z) and final read (`i-0cf9d91cae1c96a01` and
`i-0b4ee161ee438ddea`, g6e.4xlarge, launched 22:25:18Z and 22:27:08Z), all three terminated by 23:00Z; launch to STATUS 42, 28 and 23
minutes, the tally 0.69, 0.46 and 0.38. Its request store (`bench/select_1_requests`) and evidence copy (`bench/select_1_evidence`)
hold no heartbeat and are not rows; `select_2`'s scoring service (`i-0a6db67b69ce3a16f`, g6e.4xlarge, launched 23:35:19Z, terminated)
and final read (`i-04a790c3065857abc`, g6e.2xlarge, launched 23:53:34Z, terminated by 00:32Z): launch to STATUS 18 and 33 minutes,
the tally 0.29 and 0.54; `select_3`'s scoring service (`i-05120182675201042`, g6e.2xlarge, launched 02:19:32Z) and final read
(`i-09e5d12e9bd122225`, g6e.2xlarge, launched 03:31:12Z), both terminated by 04:07Z: launch to STATUS 71.5 and 24.1 minutes (1.19 and
0.40 instance-hours), the tally 1.18 and 0.39. The EC2 record holds no termination time (`StateTransitionReason` "User initiated");
each instance shuts itself down after its STATUS.
The eighteenth read's types come from EC2 alone (`aws ec2 describe-instances --filters "Name=tag:Name,Values=pg-bytegraft*"`,
read-only, 16:07Z), which lists two instances, both running and both named `pg-bytegraft_wire`: `i-02dc98307bcbe65da`, g6e.2xlarge,
launched 14:05:17Z, tag `s3prefix` `results/bytegraft/bench/wire_3c_pythia`; and `i-02b2965a546fd18b2`, g6e.4xlarge, launched
15:05:35Z, tag `s3prefix` `results/bytegraft/bench/wire_3d_pythia`. Launch to last heartbeat: 2.01 and 1.01 instance-hours, the tally
2.00 and 1.00. EC2 no longer lists the instances of the other fifteen new runs, so their types are not recorded; `JOURNAL.md` was not
read for this read. The request stores of eleven new runs (`bench/wire_1b_main_requests`, `bench/wire_2_h_requests`, and the same for
`wire_2b_h`, `wire_2c_h`, `wire_2e_h`, `wire_2f_h`, `wire_2g_h`, `wire_2h_h`, `wire_2i_h`, `wire_3c_pythia` and `wire_3d_pythia`)
and `bench/wire_cache` hold no heartbeat and are not rows. Every prefix with a `job.log` has a heartbeat (150 of 150 in the listing).
Types of the other
runs: each run's line in `JOURNAL.md` (branch
`research/bytegraft` at `d87c1dee1`). `tails_1` and `tails_2` share one line that
names g6e.4xlarge. The `olora` line names g6e.2xlarge beside `olora_2`'s commit `42d85f3d6`; `olora_1` (commit `a2defeb40`) has no
type. The `bench_2` line names no type. The launch commands in the `NOTES_*.md` files offer `g6e.2xlarge,g6e.4xlarge` in order, so
they do not settle the type; `pointer_1`'s offered g6e.4xlarge only. No `args.json` holds a type.

### All runs

| prefix under `results/bytegraft/` | start (first heartbeat, UTC) | end (UTC) | end from | STATUS | hours |
|---|---|---|---|---|---|
| `bake/1` | 11-06 03:18 | 11-06 03:24 | STATUS | `exit=1` | 0.10 |
| `bake/2` | 11-06 04:07 | 11-06 04:13 | STATUS | `exit=1` | 0.10 |
| `bake/3` | 11-06 04:26 | 11-06 04:31 | STATUS | `exit=1` | 0.09 |
| `bake/4` | 11-06 04:41 | 11-06 04:46 | STATUS | `exit=1` | 0.09 |
| `bake/5` | 11-06 04:54 | 11-06 05:00 | STATUS | `exit=1` | 0.10 |
| `bake/6` | 11-06 05:09 | 11-06 05:14 | STATUS | `exit=1` | 0.09 |
| `bake/7` | 11-06 05:24 | 11-06 05:38 | STATUS | `exit=0` | 0.22 |
| `smoke/env/1` | 11-06 05:39 | 11-06 06:03 | STATUS | `exit=0` | 0.39 |
| `smoke/ids/1` | 11-06 05:42 | 11-06 05:47 | STATUS | `exit=0` | 0.08 |
| `smoke/look/1` | 11-06 05:42 | 11-06 05:47 | STATUS | `exit=1` | 0.08 |
| `smoke/profile/1` | 11-06 06:13 | 11-06 06:19 | STATUS | `exit=0` | 0.10 |
| `smoke/look/2` | 11-06 06:28 | 11-06 06:48 | STATUS | `exit=0` | 0.34 |
| `smoke/sandbox/1` | 11-06 06:49 | 11-06 06:53 | STATUS | `exit=1` | 0.07 |
| `smoke/profile/2` | 11-06 06:50 | 11-06 06:56 | STATUS | `exit=1` | 0.11 |
| `smoke/profile/3` | 11-06 06:59 | 11-06 07:04 | STATUS | `exit=1` | 0.08 |
| `smoke/sandbox/2` | 11-06 07:07 | 11-06 07:11 | STATUS | `exit=1` | 0.07 |
| `smoke/t3/script_1` | 11-06 07:26 | 11-06 07:31 | STATUS | `exit=1` | 0.08 |
| `smoke/sandbox/3` | 11-06 07:46 | 11-06 07:50 | STATUS | `exit=0` | 0.08 |
| `smoke/t3/script_2` | 11-06 08:11 | 11-06 08:18 | STATUS | `exit=0` | 0.12 |
| `smoke/t3/script_3` | 11-06 08:36 | 11-06 08:43 | STATUS | `exit=0` | 0.13 |
| `smoke/t3/llm_1` | 11-06 08:53 | 11-06 09:19 | STATUS | `exit=0` | 0.43 |
| `smoke/rate/1` | 11-06 09:24 | 11-06 09:41 | STATUS | `exit=0` | 0.28 |
| `smoke/season_build/1` | 11-06 09:26 | 11-06 09:54 | STATUS | `exit=1` | 0.46 |
| `smoke/season_build/2` | 11-06 09:55 | 11-06 09:58 | STATUS | `exit=1` | 0.05 |
| `smoke/season_build/3` | 11-06 09:59 | 11-06 10:01 | STATUS | `exit=1` | 0.04 |
| `smoke/season_build/4` | 11-06 10:02 | 11-06 10:05 | STATUS | `exit=1` | 0.05 |
| `smoke/rate/2` | 11-06 10:04 | 11-06 10:15 | STATUS | `exit=0` | 0.19 |
| `smoke/season_build/5` | 11-06 10:06 | 11-06 10:10 | STATUS | `exit=1` | 0.06 |
| `smoke/deps/1` | 11-06 10:12 | 11-06 10:16 | STATUS | `exit=1` | 0.07 |
| `smoke/deps/2` | 11-06 10:17 | 11-06 10:23 | STATUS | `exit=1` | 0.09 |
| `smoke/deps/3` | 11-06 10:24 | 11-06 10:28 | STATUS | `exit=1` | 0.07 |
| `smoke/rate/3` | 11-06 10:27 | 11-06 10:45 | STATUS | `exit=0` | 0.30 |
| `smoke/deps/4` | 11-06 10:29 | 11-06 10:36 | STATUS | `exit=0` | 0.11 |
| `bake/v2_1` | 11-06 10:46 | 11-06 10:52 | STATUS | `exit=1` | 0.09 |
| `smoke/season_build/6` | 11-06 10:54 | 11-06 10:54 | STATUS | `exit=1` | 0.01 |
| `bake/v2_2` | 11-06 10:59 | 11-06 11:13 | STATUS | `exit=0` | 0.23 |
| `smoke/season_build/7` | 11-06 11:14 | 11-06 11:19 | STATUS | `exit=0` | 0.09 |
| `smoke/minibank/1` | 11-06 11:22 | 11-06 11:22 | STATUS | `exit=0` | 0.01 |
| `smoke/rehearsal_1/r1a` | 11-06 11:28 | 11-06 11:33 | STATUS | `exit=1` | 0.07 |
| `smoke/rehearsal_1/r1a_2` | 11-06 12:03 | 11-06 12:10 | STATUS | `exit=1` | 0.12 |
| `smoke/rehearsal_1/r1a_3` | 11-06 12:19 | 11-06 19:20 | STATUS | `exit=137` | 7.02 |
| `smoke/rehearsal_1/r1a_4` | 11-06 19:30 | 11-06 22:51 | STATUS | `exit=137` | 3.35 |
| `lease/1/sleep` | 11-07 20:35 | 11-07 21:00 | last heartbeat | `none` | 0.41 |
| `lease/1/compute` | 11-07 20:35 | 11-07 21:00 | STATUS | `exit=0` | 0.42 |
| `lease/1/killloop` | 11-07 20:35 | 11-07 21:00 | last heartbeat | `none` | 0.42 |
| `look2/1/twin` | 11-08 00:53 | 11-08 01:59 | STATUS | `exit=0` | 1.11 |
| `smoke/season_build/8/1` | 11-09 09:04 | 11-09 09:12 | STATUS | `exit=0` | 0.13 |
| `smoke/season_build/10/1` | 11-09 10:05 | 11-09 10:12 | STATUS | `exit=1` | 0.12 |
| `smoke/season_build/9/1` | 11-09 10:05 | 11-09 10:10 | STATUS | `exit=1` | 0.09 |
| `smoke/rehearsal_2/r1a_1` | 11-09 10:08 | 11-09 10:19 | STATUS | `exit=1` | 0.19 |
| `smoke/season_build/10/2` | 11-09 10:14 | 11-09 10:20 | STATUS | `exit=0` | 0.10 |
| `smoke/season_build/11/1` | 11-09 10:38 | 11-09 10:42 | STATUS | `exit=1` | 0.07 |
| `smoke/rehearsal_2/r1a_2` | 11-09 10:43 | 11-09 13:37 | STATUS | `exit=1` | 2.89 |
| `gpu_smoke/1` | 11-09 11:16 | 11-09 12:28 | STATUS | `exit=137` | 1.19 |
| `gpu_smoke/2` | 11-09 13:00 | 11-09 13:42 | STATUS | `exit=0` | 0.70 |
| `gpu_smoke/3` | 11-09 14:10 | 11-09 15:53 | STATUS | `exit=1` | 1.71 |
| `smoke/rehearsal_2/r1a_3` | 11-09 15:03 | 11-09 15:16 | STATUS | `exit=1` | 0.23 |
| `smoke/rehearsal_2/r1a_4` | 11-09 15:39 | 11-09 23:30 | STATUS | `exit=0` | 7.84 |
| `gpu_smoke/4` | 11-09 16:23 | 11-09 16:41 | STATUS | `exit=0` | 0.31 |
| `r1/r1_pre_1` | 11-09 20:59 | 11-09 21:41 | STATUS | `exit=0` | 0.70 |
| `explore/explore_pre_1` | 11-09 21:54 | 11-09 23:25 | STATUS | `exit=0` | 1.52 |
| `gpu_smoke/5` | 11-09 22:27 | 11-09 23:30 | STATUS | `exit=137` | 1.04 |
| `smoke/rehearsal_2/r1b_1` | 11-09 23:39 | 11-10 04:05 | STATUS | `exit=0` | 4.42 |
| `explore/explore_pre_2` | 11-10 00:02 | 11-10 02:02 | STATUS | `exit=0` | 2.01 |
| `explore/matched_1` | 11-10 02:38 | 11-10 03:42 | STATUS | `exit=0` | 1.06 |
| `smoke/rehearsal_2/r2_1` | 11-10 04:06 | 11-10 04:22 | STATUS | `exit=1` | 0.27 |
| `explore/matched_1m_1` | 11-10 04:11 | 11-10 04:16 | STATUS | `exit=1` | 0.08 |
| `explore/matched_1m_2` | 11-10 04:27 | 11-10 04:32 | STATUS | `exit=1` | 0.09 |
| `smoke/rehearsal_2/r2_2` | 11-10 05:22 | 11-10 06:36 | STATUS | `exit=0` | 1.24 |
| `o_transfer/o_transfer_1` | 11-10 05:42 | 11-10 05:56 | STATUS | `exit=0` | 0.22 |
| `explore/m1m_grad_1` | 11-10 06:23 | 11-10 07:26 | STATUS | `exit=0` | 1.05 |
| `explore/m1m_random_1` | 11-10 06:46 | 11-10 07:49 | STATUS | `exit=0` | 1.04 |
| `explore/m1m_lora_svd_1` | 11-10 06:47 | 11-10 07:48 | STATUS | `exit=0` | 1.03 |
| `o_transfer/o_transfer_3` | 11-10 07:56 | 11-10 08:43 | STATUS | `exit=0` | 0.78 |
| `explore/m1m_lora_lr1e-4_1` | 11-10 07:58 | 11-10 09:04 | STATUS | `exit=0` | 1.10 |
| `gpu_smoke/6` | 11-10 08:52 | 11-10 09:00 | STATUS | `exit=1` | 0.13 |
| `explore/m8m_random_ce_1` | 11-10 09:10 | 11-10 10:06 | STATUS | `exit=0` | 0.94 |
| `o_transfer/o_transfer_4` | 11-10 09:12 | 11-10 09:29 | STATUS | `exit=0` | 0.28 |
| `explore/m8m_random_1` | 11-10 09:38 | 11-10 10:42 | STATUS | `exit=0` | 1.07 |
| `explore/m1m_lora_lr3e-4_1` | 11-10 09:39 | 11-10 10:47 | STATUS | `exit=0` | 1.12 |
| `explore/m1m_grad_lr1e-4_1` | 11-10 10:21 | 11-10 11:25 | STATUS | `exit=0` | 1.06 |
| `explore/components_1` | 11-10 10:49 | 11-10 12:49 | STATUS | `exit=0` | 2.00 |
| `explore/m1m_lora_mlp_1` | 11-10 10:58 | 11-10 12:04 | STATUS | `exit=0` | 1.09 |
| `explore/m1m_lora_attn_1` | 11-10 11:33 | 11-10 12:33 | STATUS | `exit=0` | 1.00 |
| `explore/m1m_lora_l8_15_1` | 11-10 11:38 | 11-10 12:38 | STATUS | `exit=0` | 1.00 |
| `explore/m1m_lora_lr3e-5_1` | 11-10 12:20 | 11-10 13:25 | STATUS | `exit=0` | 1.09 |
| `explore/explore_pre_3` | 11-10 12:52 | 11-10 14:35 | STATUS | `exit=0` | 1.70 |
| `gpu_smoke/7` | 11-10 12:53 | 11-10 13:01 | STATUS | `exit=0` | 0.13 |
| `explore/components_2` | 11-10 13:05 | 11-10 14:26 | STATUS | `exit=0` | 1.35 |
| `explore/compress_pre_1` | 11-10 13:15 | 11-10 15:01 | STATUS | `exit=0` | 1.76 |
| `explore/m1m_lora_lr1e-3_1` | 11-10 13:41 | 11-10 14:47 | STATUS | `exit=0` | 1.10 |
| `explore/m1m_lora_fp32_1` | 11-10 14:34 | 11-10 16:23 | STATUS | `exit=0` | 1.81 |
| `o_transfer/o_transfer_5` | 11-10 14:58 | 11-10 15:15 | STATUS | `exit=0` | 0.27 |
| `explore/components_3` | 11-10 15:09 | 11-10 15:19 | STATUS | `exit=0` | 0.18 |
| `explore/components_3b` | 11-10 15:21 | 11-10 16:38 | STATUS | `exit=0` | 1.29 |
| `probe/letters_1` | 11-10 19:19 | 11-10 19:40 | STATUS | `exit=1` | 0.35 |
| `pointer/pointer_1` | 11-10 19:35 | 11-10 20:26 | STATUS | `exit=0` | 0.85 |
| `rand/rand_1` | 11-10 20:57 | 11-10 21:09 | STATUS | `exit=0` | 0.19 |
| `connector/connector_1` | 11-10 21:34 | 11-10 21:57 | STATUS | `exit=0` | 0.39 |
| `tails/tails_1` | 11-10 22:00 | 11-10 22:07 | STATUS | `exit=1` | 0.12 |
| `pointer/pointer_2` | 11-10 22:13 | 11-10 22:39 | STATUS | `exit=0` | 0.44 |
| `tails/tails_2` | 11-10 22:26 | 11-10 22:38 | STATUS | `exit=0` | 0.19 |
| `connector/connector_o_1` | 11-10 22:52 | 11-10 23:14 | STATUS | `exit=0` | 0.36 |
| `bench/bench_1` | 11-10 23:19 | 11-11 00:36 | STATUS | `exit=0` | 1.28 |
| `heads/heads_1` | 11-10 23:34 | 11-10 23:47 | STATUS | `exit=0` | 0.21 |
| `join/join_1` | 11-11 00:25 | 11-11 00:52 | STATUS | `exit=0` | 0.44 |
| `join/join_2` | 11-11 01:39 | 11-11 02:10 | STATUS | `exit=0` | 0.51 |
| `olora/olora_1` | 11-11 01:55 | 11-11 02:00 | STATUS | `exit=1` | 0.08 |
| `olora/olora_2` | 11-11 02:05 | 11-11 02:42 | STATUS | `exit=0` | 0.63 |
| `bench/bench_2` | 11-11 02:14 | 11-11 02:29 | STATUS | `exit=0` | 0.26 |
| `join/join_3` | 11-11 04:03 | 11-11 04:45 | STATUS | `exit=0` | 0.70 |
| `join/join_4` | 11-11 05:20 | 11-11 05:50 | STATUS | `exit=0` | 0.50 |
| `bank/jeopardy_1` | 11-11 06:32 | 11-11 06:36 | STATUS | `exit=0` | 0.08 |
| `pair/pair_1` | 11-11 06:53 | 11-11 07:23 | STATUS | `exit=0` | 0.50 |
| `bench/bench_3` | 11-11 07:53 | 11-11 08:26 | STATUS | `exit=0` | 0.54 |
| `join/dist_1` | 11-11 09:43 | 11-11 10:52 | STATUS | `exit=0` | 1.15 |
| `join/srows_1` | 11-11 09:43 | 11-11 10:09 | STATUS | `exit=0` | 0.44 |
| `join/map_1` | 11-11 11:56 | 11-11 12:57 | STATUS | `exit=0` | 1.01 |
| `join/diff_1` | 11-11 14:11 | 11-11 15:19 | STATUS | `exit=0` | 1.13 |
| `join/diff_2a` | 11-11 16:17 | 11-11 17:15 | STATUS | `exit=0` | 0.96 |
| `join/diff_2b` | 11-11 16:20 | 11-11 17:12 | STATUS | `exit=0` | 0.87 |
| `join/diff_3m` | 11-11 17:53 | 11-11 18:27 | STATUS | `exit=0` | 0.58 |
| `join/diff_3h` | 11-11 18:35 | 11-11 19:49 | STATUS | `exit=0` | 1.24 |
| `chain/chain_1` | 11-11 19:08 | 11-11 19:11 | STATUS | `exit=1` | 0.04 |
| `chain/chain_2` | 11-11 19:17 | 11-11 19:26 | STATUS | `exit=0` | 0.14 |
| `join/diff_4` | 11-11 20:16 | 11-11 20:39 | STATUS | `exit=0` | 0.38 |
| `bench/select_1` | 11-11 21:38 | 11-11 22:19 | STATUS | `exit=0` | 0.69 |
| `select/select_1_final_a` | 11-11 22:25 | 11-11 22:53 | STATUS | `exit=0` | 0.46 |
| `select/select_1_final_b` | 11-11 22:27 | 11-11 22:50 | STATUS | `exit=0` | 0.38 |
| `bench/select_2` | 11-11 23:36 | 11-11 23:53 | STATUS | `exit=0` | 0.29 |
| `select/select_2_final` | 11-11 23:54 | 11-12 00:26 | STATUS | `exit=0` | 0.54 |
| `bench/select_3` | 11-12 02:20 | 11-12 03:30 | STATUS | `exit=0` | 1.18 |
| `select/select_3_final` | 11-12 03:31 | 11-12 03:55 | STATUS | `exit=0` | 0.39 |
| `route/route_1` | 11-12 05:43 | 11-12 06:41 | STATUS | `exit=0` | 0.96 |
| `bench/wire_1_main` | 11-12 07:06 | 11-12 07:16 | STATUS | `exit=1` | 0.17 |
| `bench/wire_1b_main` | 11-12 07:26 | 11-12 08:11 | STATUS | `exit=0` | 0.76 |
| `bench/wire_2_h` | 11-12 07:32 | 11-12 09:00 | STATUS | `exit=0` | 1.47 |
| `bench/wire_2b_h` | 11-12 07:49 | 11-12 08:29 | STATUS | `exit=0` | 0.67 |
| `bench/wire_2c_h` | 11-12 08:30 | 11-12 10:12 | STATUS | `exit=0` | 1.71 |
| `bench/wire_2d_h` | 11-12 09:00 | 11-12 09:43 | STATUS | `exit=0` | 0.72 |
| `bench/wire_2f_h` | 11-12 09:52 | 11-12 11:39 | STATUS | `exit=0` | 1.79 |
| `bench/wire_2e_h` | 11-12 10:14 | 11-12 11:36 | STATUS | `exit=0` | 1.36 |
| `bench/wire_2g_h` | 11-12 10:59 | 11-12 12:02 | STATUS | `exit=0` | 1.06 |
| `bench/wire_2h_h` | 11-12 11:32 | 11-12 12:20 | STATUS | `exit=0` | 0.80 |
| `bench/wire_2i_h` | 11-12 12:12 | 11-12 13:33 | STATUS | `exit=0` | 1.34 |
| `bench/wire_3_pythia` | 11-12 13:08 | 11-12 13:19 | STATUS | `exit=1` | 0.18 |
| `bench/wire_3b_pythia` | 11-12 13:36 | 11-12 13:51 | STATUS | `exit=1` | 0.25 |
| `bench/wire_3c_pythia` | 11-12 14:05 | 11-12 16:05 | last heartbeat | `none` | 2.00 |
| `bench/wire_2j_h` | 11-12 14:17 | 11-12 14:37 | STATUS | `exit=1` | 0.33 |
| `bench/wire_3d_pythia` | 11-12 15:06 | 11-12 16:06 | last heartbeat | `none` | 1.00 |

### Nineteenth read, 2026-11-13 00:27Z (the coordinator; the same script and inputs, copied to the session scratch folder `tally19/`)

**Total: 118.12 instance-hours over 162 prefixes** (the script's own total; four prefixes have no STATUS, among them
`bench/wire_2t_h`, launching at the read, and `bench/wire_2m_h`, which was ended with `pg kill` after its stored results were
checked). With the seeding jobs (0.06, 0.02, and the three of 2026-11-12 for `HuggingFaceTB/SmolLM2-1.7B` and
`deepseek-ai/deepseek-coder-1.3b-base`, each about 0.02 by launch to DONE marker, added by hand): about **118.26 of 200**.
The two runs that were running at the eighteenth read ended at 2.00 (`wire_3c_pythia`) and 1.35 (`wire_3d_pythia`).
Rows new or changed since the eighteenth read (start and end UTC; types from the launchers' printed lines in the session
scratch folder `ops/` and `<session>/launch.out`: `wire_3f_pythia`, `wire_4_smollm2`, `wire_4b_smollm2`, `wire_3i_pythia`
g6e.4xlarge; `wire_2l_h` g6e.4xlarge; the others g6e.2xlarge where printed, else not recorded):

| prefix | start | end | end from | STATUS | hours |
|---|---|---|---|---|---|
| `bench/wire_3c_pythia` | 11-12 14:05 | 11-12 16:27 | STATUS | `exit=0` | 2.37 |
| `bench/wire_3d_pythia` | 11-12 15:06 | 11-12 16:23 | STATUS | `exit=0` | 1.28 |
| `bench/wire_3e_pythia` | 11-12 16:29 | 11-12 17:52 | STATUS | `exit=0` | 1.38 |
| `bench/wire_2l_h` | 11-12 16:33 | 11-12 17:03 | STATUS | `exit=0` | 0.50 |
| `bench/wire_3f_pythia` | 11-12 17:13 | 11-12 18:34 | STATUS | `exit=0` | 1.35 |
| `bench/wire_2m_h` | 11-12 18:01 | 11-12 18:37 | last heartbeat | `none` | 0.60 |
| `bench/wire_5_dscoder` | 11-12 19:25 | 11-12 20:45 | STATUS | `exit=0` | 1.34 |
| `bench/wire_4_smollm2` | 11-12 19:28 | 11-12 19:44 | STATUS | `exit=1` | 0.27 |
| `bench/wire_4b_smollm2` | 11-12 20:41 | 11-12 22:25 | STATUS | `exit=0` | 1.73 |
| `bench/wire_3h_pythia` | 11-12 21:08 | 11-12 21:45 | STATUS | `exit=0` | 0.62 |
| `bench/wire_3i_pythia` | 11-12 22:00 | 11-12 22:26 | STATUS | `exit=0` | 0.43 |
| `bench/wire_2q_h` | 11-12 22:53 | 11-12 23:06 | STATUS | `exit=1` | 0.20 |
| `bench/wire_2s_h` | 11-12 23:54 | 11-13 00:11 | STATUS | `exit=0` | 0.28 |
| `bench/wire_2t_h` | 11-13 00:14 | 11-13 00:14 | last heartbeat | `none` | 0.00 |

Sessions that gave no read and why (`meta/FAILURES.md`): `wire_2l_h` 0.50 (stopped before its search: the token-level `exact`
was 0 on H), `wire_4_smollm2` 0.27 (a float32 allowance at start), `wire_2q_h` 0.20 (the service exited on its first batched
sweep). `wire_2m_h` 0.60 gave the count validation and was ended before a search that would have taken 25 minutes per step.

## API dollars by run

Each editor run's `out/metrics.json` `meter.dollars` (equal to its `out/meter.json` `dollars`), all on key 1:

| run (prefix under `results/bytegraft/`) | dollars | turns |
|---|---|---|
| `smoke/t3/llm_1` | 0.147419 | 9 |
| `r1/r1_pre_1` | 0.2271724 | 11 |
| `explore/explore_pre_1` | 0.726804 | 26 |
| `explore/explore_pre_2` | 1.2311096 | 46 |
| `explore/explore_pre_3` | 1.1950386 | 34 |
| `explore/compress_pre_1` | 0.8371138 | 28 |
| **total** | **4.3646574** | |

Not spend: ten scripted runs started before the metering fix `e59a185b6` carry stand-in meters, 0.014 each for `m1m_grad_1`,
`m1m_random_1`, `m1m_lora_svd_1`, `m1m_lora_lr1e-4_1`, `m1m_lora_lr3e-4_1`, `m8m_random_1`, `m8m_random_ce_1`, 0.018 for `matched_1`
and 0.020 for `smoke/t3/script_2` and `script_3` (0.156 together; `2026-11-10_bytegraft_runs.md` explains). Every later scripted run
reads 0.0. The rehearsal rounds (`smoke/rehearsal_*`) have no meter. Key 1 with the other projects' 10.602: 14.97 spent, unchanged
since `2026-11-10_bytegraft_runs.md`'s afternoon read.

Second read, 2026-11-11 02:45Z: no new editor run and no new cost record. The last `out/meter.json` under `results/bytegraft/` is
`explore/components_3b`'s (2026-11-10 16:38Z). None of the 14 runs in the table above wrote one, and none of their `args.json` names
an API key or an editor model; they are scripted GPU jobs and the bench server. The BYTEGRAFT API figure stays $4.3646574. Key 1's
14.97 was not read again.

Third read, 2026-11-11 04:58Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s. `join_3`
wrote none, and its `args.json` names no API key or editor model. The BYTEGRAFT API figure stays $4.3646574.

Fourth read, 2026-11-11 05:59Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s. `join_4`
wrote none, and its `args.json` names no API key or editor model. The BYTEGRAFT API figure stays $4.3646574.

Fifth read, 2026-11-11 07:32Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s. `jeopardy_1`
and `pair_1` wrote none, and their `args.json` name no API key or editor model. The BYTEGRAFT API figure stays $4.3646574.

Sixth read, 2026-11-11 08:44Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s. `bench_3`
wrote none, and its `args.json` names no API key or editor model. The BYTEGRAFT API figure stays $4.3646574.

Seventh read, 2026-11-11 11:00Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s.
`srows_1` and `dist_1` wrote none, and their `args.json` name no API key or editor model; the seeding job runs no model. The
BYTEGRAFT API figure stays $4.3646574.

Eighth read, 2026-11-11 13:10Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s. `map_1`
wrote none, and its `args.json` names no API key or editor model. The BYTEGRAFT API figure stays $4.3646574.

Ninth read, 2026-11-11 15:28Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s. `diff_1`
wrote none, and its `args.json` names no API key or editor model. The BYTEGRAFT API figure stays $4.3646574.

Tenth read, 2026-11-11 17:28Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s. `diff_2a` and
`diff_2b` wrote none, and their `args.json` name no API key or editor model. The BYTEGRAFT API figure stays $4.3646574.

Eleventh read, 2026-11-11 18:36Z: still no new cost record; the last `out/meter.json` is still `explore/components_3b`'s.
`diff_3m` wrote none, and its `args.json` names no API key or editor model. The BYTEGRAFT API figure stays $4.3646574.

Twelfth read, 2026-11-11 19:31Z: no new cost record; `chain_1` and `chain_2` wrote none. The BYTEGRAFT API figure stays
$4.3646574.

Thirteenth read, 2026-11-11 19:55Z: no new cost record; `diff_3h` wrote none. The BYTEGRAFT API figure stays $4.3646574.

Fourteenth read, 2026-11-11 20:45Z: no new cost record; `diff_4` wrote none, and its `args.json` names no API key or editor model.
The BYTEGRAFT API figure stays $4.3646574.

Fifteenth read, 2026-11-11 23:00Z: no new cost record; `select_1`'s three runs wrote none, and their `args.json` name no API key or
editor model. The two agents' token use is not in any record here. The BYTEGRAFT API figure stays $4.3646574.

Sixteenth read, 2026-11-12 00:31Z: no new cost record; `select_2`'s two runs wrote none, and their `args.json` name no API key or
editor model. The BYTEGRAFT API figure stays $4.3646574.

Seventeenth read, 2026-11-12 04:05Z: no new cost record; `select_3`'s two runs wrote none, and their `args.json` name no API key or
editor model. The BYTEGRAFT API figure stays $4.3646574.

Eighteenth read, 2026-11-12 16:06Z: no new cost record; the listing holds 27 `meter.json` objects, the newest still
`explore/components_3b`'s (2026-11-10 16:38:53Z). The seventeen new runs' `args.json` were not read. The BYTEGRAFT API figure stays
$4.3646574.

Running at 16:07Z, 2026-11-12: two instances (`aws ec2 describe-instances`, Name `pg-bytegraft*`): `i-02dc98307bcbe65da`
(`bench/wire_3c_pythia`, last heartbeat 16:05:58Z, no STATUS) and `i-02b2965a546fd18b2` (`bench/wire_3d_pythia`, last heartbeat
16:06:12Z, no STATUS); the last STATUS is `bench/wire_2j_h`'s at 14:37:22Z. Running at 04:07Z, 2026-11-12: none (`aws ec2 describe-instances`; `select_3`'s two instances terminated); the last STATUS is
`select/select_3_final`'s at 03:55:20Z. Running at 00:32Z, 2026-11-12: none (`aws ec2 describe-instances`; `select_2`'s two instances
terminated); the last STATUS is
`select/select_2_final`'s at 00:26:19Z. Running at 23:02Z: none (`aws ec2 describe-instances`;
`select_1`'s three instances terminated); the last STATUS is
`select/select_1_final_a`'s at 22:53:41Z. Running at 20:47Z: none (`aws ec2 describe-instances`; `diff_4`'s instance terminated); the
last STATUS is `join/diff_4`'s at
20:39:56Z. Running at 19:55Z: none (`aws ec2 describe-instances`, running or pending, returned none); the last STATUS is
`join/diff_3h`'s at 19:49:39Z. Running at 19:31Z: one instance, `i-04ecee212db1df94c` (`join/diff_3h`, last heartbeat 19:31:39Z, no
STATUS); the last
STATUS is
`chain/chain_2`'s at 19:26:29Z. Running at 18:36Z: one instance, `i-04ecee212db1df94c` (g6e.2xlarge, `join/diff_3h`, launched
18:34:32Z; `aws ec2
describe-instances`, running or pending). Every prefix has a STATUS except `lease/1/sleep` and `lease/1/killloop` (ended 2026-11-07)
and `join/diff_3h` (running); the last STATUS is `join/diff_3m`'s at 18:27:56Z. At 17:28Z: none, the last STATUS `join/diff_2a`'s at
17:15:21Z. At 15:34Z: none, the
last STATUS `join/diff_1`'s at 15:19:17Z. At 13:17Z: none, the
last STATUS `join/map_1`'s at 12:57:20Z. At 11:00Z: none, the
last STATUS `join/dist_1`'s at 10:52:14Z. At 08:44Z: none, the
last STATUS `bench/bench_3`'s at 08:26:13Z. At 07:32Z: none, the
last STATUS `pair/pair_1`'s at 07:23:32Z. At 06:00Z: none, the last STATUS `join/join_4`'s at 05:50:32Z. At 04:59Z: none, the last
STATUS `join/join_3`'s at 04:45:55Z. At 02:45Z: none, the last
STATUS `olora/olora_2`'s at 02:42:42Z.

## What the tally cannot know

- Boot before the first heartbeat and shutdown after STATUS. Seventeen launch times are on record: `pointer_1` launched at 19:35Z and
  wrote its first heartbeat at 19:35:46Z; `bench_1` launched at 23:18:38Z (`JOURNAL.md`) and wrote its first at 23:19:16Z;
  `join_3` launched at 04:03:11Z (EC2 `LaunchTime`) and wrote its first at 04:03:42Z; `join_4` launched at 05:19:54Z (EC2) and
  wrote its first at 05:20:24Z; `jeopardy_1` launched at 06:31:43Z (EC2) and wrote its first at 06:32:18Z; `pair_1` launched at
  06:52:55Z (EC2) and wrote its first at 06:53:40Z; `bench_3` launched at 07:52:56Z (EC2) and wrote its first at 07:53:36Z; `dist_1`
launched at 09:42:31Z (EC2) and wrote its
  first at 09:43:07Z; `srows_1` launched at 09:42:38Z (EC2) and wrote its first at 09:43:11Z; `map_1` launched at 11:55:45Z
  (EC2) and wrote its first at 11:56:35Z; `diff_1` launched at 14:10:50Z (EC2) and wrote its first at 14:11:32Z; `diff_2a` launched
at 16:16:39Z (EC2) and
  wrote its first at 16:17:35Z; `diff_2b` launched at 16:18:30Z (EC2) and wrote its first at 16:20:08Z;
  `diff_3m` launched at 17:52:22Z (EC2) and wrote its first at 17:53:01Z; `diff_3h` launched at 18:34:32Z (EC2) and wrote its first
  at 18:35:22Z; `chain_1` launched at 19:07:54Z and wrote its first at 19:08:28Z; `chain_2` at 19:17:04Z and 19:17:51Z. One
  end time after STATUS is on record: `studies/bytegraft/results/bench_q3/README.md` gives 08:32:29Z for `bench_3`, 6.3 minutes
  after its STATUS; EC2's record read at 08:44Z holds no time (`StateTransitionReason` "User initiated"). At the assumed minute at
  each end, the 125 runs add about 4.2 instance-hours. `NOTES_olora.md` puts `olora_1` at about 8
  instance-minutes; the tally has 4.7 (01:55:58Z to 02:00:40Z). These inputs cannot say how much of the 3.3 minutes is boot.
  At the eighteenth read nineteen launch times are on record, not seventeen: `wire_3c_pythia` launched at 14:05:17Z (EC2) and wrote
  its first heartbeat at 14:05:55Z; `wire_3d_pythia` launched at 15:05:35Z (EC2) and wrote its first at 15:06:10Z.
- An instance that never wrote a heartbeat, or ran without a prefix under `results/bytegraft/`. The launch registry and EC2 were not
  read (EC2 was read for `join_3`, `join_4`, `jeopardy_1`, `pair_1`, `bench_3`, `dist_1`, `srows_1`, `map_1`, `diff_1`, `diff_2a` and
  `diff_2b`, `diff_3m`, `diff_3h`, `chain_1` and `chain_2` only). Every prefix with a `job.log` has a heartbeat (125 of 125), so no
  job that started its
  log is missing. Jobs outside `results/bytegraft/`, such as
  the seeding job above, are added by hand. At the eighteenth read the count is 150 of 150, two seeding jobs are added by hand, and
  EC2, read with the `pg-bytegraft*` name filter, lists only the two running instances.
- A launch whose first heartbeat had not reached S3 by 19:55Z.
- The instance type, which is in none of the S3 inputs; three phase-2 runs (`probe/letters_1`, `olora/olora_1`, `bench/bench_2`)
  have no type on record. At the eighteenth read eighteen have none: those three and the fifteen new runs other than
  `wire_3c_pythia` and `wire_3d_pythia`.
- vCPU-hours: the count is per instance, so an hour on a g6e.4xlarge (16 vCPUs) counts the same as an hour on a g6e.2xlarge (8),
  and an hour on the CPU instance m7i.large (2 vCPUs, no GPU) the same again.

## Incidents

- 2026-11-11 about 06:25Z: the laptop's data volume had 2.5 GiB free. The coordinator removed 30 dry-run work folders of phase 1
  from the session's scratch folder (29 GB; none newer than 2026-11-10 19:00Z, none referenced by the study's documents) and kept
  both virtual environments; 31 GiB free afterwards.
- 2026-11-11: two waiter shells of a build agent each waited with `pgrep -f` on a string that the other's command line held, so
  neither ended. The coordinator stopped both. Agents now wait on a process id or a log line.
- 2026-11-11, reported by the third audit's agent to the coordinator (not in `AUDIT_2026-11-11c.md`): the weight-seeding log of
  `dist_1` holds the Hugging Face access token in plain text. Cause: the seeding scripts trace every command (`set -ex`) while they
  export the token read from SSM. `infra/aws_pg/seed_weights_cpu.sh` switches tracing on at line 21 and exports at line 47;
  `seed_weights.sh` at lines 10 and 30; `seed_datasets_cpu.sh` at lines 33 and 49; none of the three switches tracing off before
  the export (read in the repository, 2026-11-11). Scope, measured by the coordinator at about 13:55Z by streaming each log through
  a pattern count (no value printed or stored, no local copy): two lines holding one distinct token in each of
  `seed/dist_1/seed.log`, `seed/bytegraft/seed.log`, `seed/seed.log`, `seed/stagediff/seed.log` and `datasets/seed.log`; none in
  `datasets/eval_subsets/seed.log`. Stored versions and last write (`aws s3api list-object-versions`, metadata only, read-only,
  2026-11-11 about 14:00Z): `seed/dist_1/seed.log` 10 versions, 2026-11-11 09:40:29Z; `seed/bytegraft/seed.log` 16, 2026-11-06
  03:13:54Z; `seed/seed.log` 80, 2026-09-04 06:30:18Z; `seed/stagediff/seed.log` 28, 2026-09-05 01:34:49Z; `datasets/seed.log` 60,
  2026-09-03 23:04:00Z. So the behaviour predates this study, and three of the five logs belong to other work. The bucket
  `pg-lineage-769063704696` is private to the account (all four public-access blocks on) and versioned (`get-public-access-block`,
  `get-bucket-versioning`, read-only). Nothing was deleted or changed: removing stored versions cannot be undone, and three of the
  logs are not this study's. Open for the owner: rotate the token; then redact or remove the logs' stored versions, and switch
  tracing off around the export in the three scripts. This study launches no seeding job until the scripts are fixed. No log was
  read for this note.

- **2026-11-12 03:54Z, a shutdown schedule changed on a misreading (the coordinator).** During `select_3`'s final read
  (`i-09e5d12e9bd122225`) the launcher's printed `deadline_utc` (03:56:12Z) was read as the instance's end time while the job's
  progress file showed about two minutes of decoding left. The coordinator moved the schedule `pg-reap-i-09e5d12e9bd122225` to
  `at(2026-11-12T04:16:12)`. The printed time was the first 25-minute lease; the schedule in force already read
  `at(2026-11-12T04:11:56)`, so the change moved the end time by about four minutes and was not needed. Timezone, state and
  delete-after-completion were kept; the instance ended itself at 03:55:20Z with `exit=0`. No other schedule or instance was
  touched. The time in force is read with `pg audit`; the class is in `meta/FAILURES.md`.

