# M1 journal

One line per event, UTC. Spec: `studies/next/07_PICKS/M1_SPEC.md`. Infrastructure and cost: `infra/aws_pg/operations/`.

- 2026-11-05T16:14Z Pre-launch checks of §9.5 S1 passed on `m1-freeze-1` (`8f34b6629`): corpus and six references on S3, attempt prefix empty, five bank files sha256-equal to `m1.BANK_SHA` (`07_PICKS/M1_OFFLINE_GATE.md` §K0 record).
- 2026-11-05T16:15:46Z Five bank files uploaded to `results/next_m1/inputs/`; downloaded back, sha256 equal.
- 2026-11-05T16:17:34Z L1 `k0-01` launched, `i-047efd8fa80c4254c`, g6e.2xlarge (L40S).
- 2026-11-05T16:31:38Z K0 PASS: 1,535 of 1,535 exemplar activations of T_15 bit-identical to the bank; subset 1.000; failing inputs failed (T_14 values median 0.3144, positions + 1 share 0.1355). Corpus NLL on the first 120,000 tokens 2.675372037760417, equal to the bank. `banks/k0-01/k0/m1/metrics.json`.
- 2026-11-05T16:33:05Z References step done: six count files, `gates_pass` true; t15 has 2 poles with fewer than 50 filled slots (7 and 2). No cm_share computed.
- 2026-11-05T16:33:09Z STATUS `exit=0`. Stop rule at the measured 3,337.75 tokens/s and 76.0 MB/s: 10.02 GPU-h in all, below 11.7.
- Next: freeze 2 (§9.5 S3), not run.
