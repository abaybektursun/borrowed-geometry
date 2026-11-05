# M1 journal

One line per event, UTC. Spec: `studies/next/07_PICKS/M1_SPEC.md`. Infrastructure and cost: `infra/aws_pg/operations/`.

- 2026-11-05T16:14Z Pre-launch checks of §9.5 S1 passed on `m1-freeze-1` (`8f34b6629`): corpus and six references on S3, attempt prefix empty, five bank files sha256-equal to `m1.BANK_SHA` (`07_PICKS/M1_OFFLINE_GATE.md` §K0 record).
- 2026-11-05T16:15:46Z Five bank files uploaded to `results/next_m1/inputs/`; downloaded back, sha256 equal.
- 2026-11-05T16:17:34Z L1 `k0-01` launched, `i-047efd8fa80c4254c`, g6e.2xlarge (L40S).
- 2026-11-05T16:31:38Z K0 PASS: 1,535 of 1,535 exemplar activations of T_15 bit-identical to the bank; subset 1.000; failing inputs failed (T_14 values median 0.3144, positions + 1 share 0.1355). Corpus NLL on the first 120,000 tokens 2.675372037760417, equal to the bank. `banks/k0-01/k0/m1/metrics.json`.
- 2026-11-05T16:33:05Z References step done: six count files, `gates_pass` true; t15 has 2 poles with fewer than 50 filled slots (7 and 2). No cm_share computed.
- 2026-11-05T16:33:09Z STATUS `exit=0`. Stop rule at the measured 3,337.75 tokens/s and 76.0 MB/s: 10.02 GPU-h in all, below 11.7.
- 2026-11-05T16:44:06Z Freeze 2: `python -m infra.pg.m1 freeze` printed `M1_FREEZE_OK` (run from 16:43:13Z, 53 s). τ = 0.0082, 0.0066, 0.0023, 0.0035; ε_dev ≤ 2.8e-5; κ = 0.183, 0.177, 0.192, 0.202; bar before identity = τ. On the 30 ordered reference pairs, SUPPORTED fired 26 times and REFUTED 85 times, both in every band. `thresholds.json` sha256 `4bb56ded…` (`07_PICKS/M1_OFFLINE_GATE.md` §Freeze 2).
- 2026-11-05T16:48:47Z Freeze 2 committed, `e76b318aa502`, tag `m1-freeze-2`.
- 2026-11-05T16:57:40Z L2 `mix-a-01` launched (start_a, M, R), `i-01ca98670df35bb1c`, g6e.2xlarge (L40S), from `m1-freeze-2`. `mix-b-01` (start_b, G) not yet launched: no g6e.2xlarge capacity (`infra/aws_pg/operations/2026-11-05_next_m1_harvests.md`).
- 2026-11-05T17:09:06Z start_a's download ran at 25.3 MB/s (K0: 76.0). Projection at that rate: 10.87 GPU-h in all, below the stop rule's 11.7. `mix-a-01` would end about 6 min before its 390-min kill.
- 2026-11-05T17:14:18Z L2 `mix-b-01` launched (start_b, G), `i-0bcf8476da3757298`, g6e.2xlarge (L40S), from `m1-freeze-2`. Both L2 instances are one instance type, so the identity pair shares it. The g6e.4xlarge fallback was not needed.
- 2026-11-05T18:58:21Z start_a done (`mix-a-01`). Pulled to `banks/start_a/` (untracked). Laptop gate check (`scratchpad/m1_run/gates.py`, no share computed): every §4 instance and harvest gate passes and every failing input fails. NLL on the first 120k tokens 2.7815 (band 2.40–3.20); 20,560,068 tokens scored; 0 dead poles; every pole has 50 filled slots; the 640 grid poles' directory counts rebuilt from `samples/contexts.jsonl` equal `counts.npz` (sha256 `8c332d7d…`). `pg_git_sha` `e76b318aa502`, L40S. M downloading from 18:58:54Z.
- 2026-11-05T19:11Z start_b done (`mix-b-01`). Pulled to `banks/start_b/`. Laptop gate check: every §4 gate passes and every failing input fails. NLL on the first 120k tokens 2.781479736328125, equal to start_a. `counts.npz` sha256 `8c332d7d…` equal to start_a's: the identity pair's count files are byte-identical. Download 63.5 MB/s. G downloading.
