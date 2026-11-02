# REALIZEDNULL — handoff (end of S2, 2026-11-01; times UTC, 2026-11-02)

roster 12: run 3 · unrun 6 · parked 3

- **Run:** R1, R2 and A-DISC.
- **Parked:** R3c, R4c and R5c. Their frozen conditions did not fire: R2's mode is `causal` and G-MASK passed;
  no sd(ln r_d) on D exceeds 0.22; no instance was lost.
- **Unrun:** A-UNBLIND, CRIT, S2-R6a, S2-R6, S2-R7 and S2-A.

R2 finished with `exit=0`. The discovery phase ran and `thresholds.json` is sealed. Next is S3: unblind once
(§9.5). Nothing of this study is running.

## State

- **Branch:** `science/realizednull` in the worktree `/Users/abaybektursun/projects/interp_research-realizednull`.
- **Tags:**
  - `realizednull-freeze-v1.0` = `0f0384c8210afa56bae8c3eaf2d0063bfdb4869a`.
  - `realizednull-code-v1.1` → `a86433439d4cc0a8da04a68cafe6ec536f86c5e6`, the commit R2 was stamped and launched
    from. `realizednull-code-v1.2` was not needed (no crash, no relaunch).
- **G-SEAL:** sha256(`results/pg1_full_a1/thresholds.json`) =
  **`abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3`**, committed in `JOURNAL.md` by
  **`bdc0f4b85ff0667d05bfab32e57e4ce5d446f981`** ("realizednull: thresholds sha256 before unblinding",
  2026-11-02T06:43:24Z). `seal_check` accepts it.
- **S2 commits:**
  - `d37024de5`: resumption journal entry.
  - `1aceca439`, `a72ac68ef`: the R2 outcome, the D sample check and the preflight.
  - `512f89b8e`: R2 results without F, the discovery outputs, and the journal entries for the gates, DISCOVERY
    statistics, predictions and the R3/R4 decisions.
  - `bdc0f4b85`: the sha256.
  - The commit holding this handoff.
- **Pytest gate:** the four-file gate passed on this tree, 165 passed, before the discovery phase ran.
- **Untracked:** `infra/pg/realizednull_provenance.json` (the stamp; leave it), plus 205 R2 sample files under
  `results/pg1_full_a1/samples/discovery/`. Only `coverage.json` and the ten files the sample check opened are
  committed; the rest total 118 MB. All 205 are still on disk and on S3.
  - **Do not change, add or delete any file in `results/pg1_full_a1/` before the unblind.** The unblind
    re-hashes the run files (229) and raises if any differs from `discovery.json → inputs`.
  - If the directory is lost, re-run the §9.4 step 2 sync and the `job.log` copy below (identical bytes from S3),
    then restore `thresholds.json`, `discovery.json` and `controls.json` from git (`512f89b8e`).
  - Do not re-run `--phase discovery`: it rewrites `thresholds.json`.

## R2

| attempt | prefix | type | instance | outcome |
|---|---|---|---|---|
| a1 | `results/realizednull_pg1_full_a1` | `g6.xlarge` (us-east-1d) | `i-008df0960e7fd78f2`, launched 04:45:04Z | STATUS `exit=0` at 06:36:34Z; 218 arms, 3 skipped (`rt2x_s0..s2`, unreachable at layer 17) |

- Launch flags: `--args " --mask native --n-construct 64" --budget-min 180`.
- Job time 04:48:16–06:36:14Z (1 h 48 min). The instance ran about 1.88 h, about $1.52.
- `pg ack` done. At 06:38Z `pg ps` showed nothing running. `pg audit` lists one orphan reaper,
  `pg-reap-i-008df0960e7fd78f2`; it deletes itself after firing.
- **Local copy:** `studies/realizednull/results/pg1_full_a1/`. It holds `out/` without `sealed/`, `banks.npz` and
  `grams_c.npz`, plus `job.log`, `STATUS` and `heartbeat.jsonl`.
- **Journal entries:** "S2: R2 finished; D sample check, then preflight", "S2: discovery phase on R2", "S2:
  predictions before unblinding", "S2: R3 and R4 decisions" and "S2: thresholds sha256 before unblinding".

### Discovery, in short (DISCOVERY, D = windows 64–97)

- **Preflight:** every gate passes.
  - G-PRE1: ppl 22.02891.
  - G-PRE2: 0.152493.
  - G-PRE3: 0.452823.
  - G-PRE4: 8 of 8.
  - Native mode `causal`; forced masks on, all three self-tests pass.
- **Gates:** every gating gate passes, and G-NOLEAK finds 0 leaks. The only failing records gate nothing:
  - G-GEN rejects rt draw 6 and emt draw 6.
  - rt2x fails G-REACH and G-EXHAUST, so it is excluded from G-DOSE. G-DOSE checks one step, rt/rthalf = 2.107.
- **Statistics:**

  | stat | value [95% interval] |
  |---|---|
  | θ_E | 2.2726 [2.0670, 2.4905] |
  | θ_M | 25.68 [15.08, 77.86] |
  | θ_R | 0.4255 [0.3804, 0.4724] |
  | θ_T | 3.2436 [2.9648, 3.5449] |

  - θ_M is formed because G-MDENOM does not fire.
  - On D the band's cost lies above the RT prediction interval.
- **Power and thresholds:**
  - p_control_rule_at_1 0.9889.
  - h2_reachable_at_1.30 **false**.
  - p_beyond_at_1.30 0.0001, so any BEYOND-* on F carries `LOW-POWER`.
  - power_E 0.9968, power_M 1.0000, power_T 0.9939.
  - f_H2 0.0256 and ε_M 0.002.
  - The top-up does not fire: the largest s is 0.1798.

## Exact next commands (S3, §9.5)

From the worktree root. The only R2 sync that touches F:

```
cd /Users/abaybektursun/projects/interp_research-realizednull
git log -p studies/realizednull/JOURNAL.md | grep abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3
aws s3 sync s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/out/ \
    studies/realizednull/results/pg1_full_a1/ \
    --exclude "*" --include "sealed/*" --exclude "banks.npz" --exclude "grams_c.npz" \
    --profile fuelos --region us-east-1
python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/pg1_full_a1 \
    --phase unblind --thresholds-sha256 abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3
python3 scripts/realizednull_figures.py --verdict studies/realizednull/results/pg1_full_a1/verdict.json
```

- No `--topup-run-dir` and no `--r2-run-dir`: R3 and R4 did not run.
- Step order:
  1. The unblind evaluates G-ID1/3 on windows 98–195, then the §6.4 tree. It writes `verdict.json` and
     `registry.json`. This is the one unblinding.
  2. Open `sealed/samples/*` for the band, one EM, one RT and one EM_T draw, and the mean rows. Answer the four
     questions in the journal before writing any number (§9.5 step 3).
  3. Fill §11's grid one to one in `RESULT.md`'s draft table. Write `CLAIMS.md`.
  4. Run the figures (F1–F5).
  5. A different model reads the artifacts (the coordinator runs `result-review` on `studies/realizednull/results/`)
     before `RESULT.md` is written.
  6. §9.5 step 7 decides whether session 2 is due.
  7. Finish with `pg ps`, `pg audit` and `HANDOFF.md`.

## Not settled

1. **θ_M sits on a thin denominator.** c_D(band_mean) is 0.0053 nats/token, with interval [0.0015, 0.0090].
   - θ_M's upper end is 77.9, and 26 of 10,000 bootstrap replicates are degenerate (G-BOOT:M 0.0026 ≤ 0.01).
   - G-MDENOM did not fire, because the interval's top (0.0090) is above max c(haar_mean) (0.0077). By the frozen
     rule θ_M decides step M, not Δ_M.
   - S3 should report the absolute costs beside θ_M: em_mean geometric mean 0.1350, band_mean 0.0053.
2. **The exploratory dose fit's draw-bootstrap interval is [−3.58, 1.48] around b = 1.073.** It has 42 points:
   39 RT draws near N(band) and 3 RT_half draws near 0.5 · N(band). A resample with few or no RT_half points has
   almost no spread in ln N, which likely explains the interval. This is not checked, and it gates nothing.
3. **The direction on D is the opposite of the GB-2c expectation.** θ_R is 0.43: RT draws matched to the band's
   realized perturbation cost less than half the band. EM and EM_T cost more than the band (θ_E 2.27, θ_T 3.24).
   This is a D statistic; the verdict is F's. By §1.3 and CLAUDE.md, a result this large gets the critic's
   scrutiny of the RT construction's per-layer N (light layer 0 is free in the match) before it is believed.
4. **Carried from S1, now moot or open.**
   - x_rt, Δ_M and the decision bootstrap under pooling: moot, since R4 did not run.
   - The untested `--r2-run-dir` path: moot, since R3 did not run.
   - `progress.json → arms_done` lists the skipped `rt2x` arms (bookkeeping).
   - The S1c journal's "63 of 63" should read 65 of 65.
5. **Commit trailer.** S2's commits carry `Co-Authored-By: Claude Fable 5.1` as the brief asked. The model that
   wrote them is Claude Opus 5.5, as in S1.

## Resume steps

1. `git -C /Users/abaybektursun/projects/interp_research-realizednull log --oneline -6`. Expect this handoff's
   commit on top of `bdc0f4b85`. Run `git tag -l "realizednull-*"` and expect three tags.
2. Run `./infra/aws_pg/pg ps` and expect no `realizednull` instance.
3. Check `shasum -a 256 studies/realizednull/results/pg1_full_a1/thresholds.json`. It must print `abf25fbc…98e3`.
4. Read SPEC §9.5, §6.4 and §11, and the journal entries of S2. Then run the commands above, in order, once.
