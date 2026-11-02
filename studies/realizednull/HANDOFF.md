# REALIZEDNULL — handoff (end of S3, 2026-11-01; times UTC, 2026-11-02)

roster 12: run 4 · unrun 5 · parked 3

- **Run:** R1, R2, A-DISC and A-UNBLIND.
- **Parked:** R3c, R4c and R5c. Their frozen conditions did not fire (R2's mode is `causal` and G-MASK passed; no
  sd(ln r_d) on D exceeds 0.22; no instance was lost).
- **Unrun:** CRIT, S2-R6a, S2-R6, S2-R7 and S2-A.

The one unblinding ran at 06:47:08Z. **Verdict on R2 (the decision run): `BEYOND-COSTLIER`, notes `[LOW-POWER]`.**
Next is the critic read, then `RESULT.md`. Nothing of this study is running.

## Verdict (F = windows 98–195, 98 windows; `results/pg1_full_a1/verdict.json`)

| stat | θ on F [95% decision interval] | draws | rule | step |
|---|---|---|---|---|
| θ_E (em / band, zero) | 2.2574 [2.1008, 2.4229] | 40 | lo > δ = 1.1404 | passes |
| θ_M (em_mean / band_mean, mean) | 14.1560 [11.0043, 20.1917] | 40 | lo > δ (G-MDENOM did not fire) | passes |
| θ_R (rt / band, zero) | 0.4455 [0.4122, 0.4801] | 39 | hi < 1/δ = 0.8769: COSTLIER side | decides |
| θ_T (emt / band, zero) | 3.1947 [2.9779, 3.4302] | 39 | read only after `CONTROL-RULE` | not entered |

- Band against the RT prediction interval: x_band −1.7823 (0.168254 nats/token) is above PI [−2.9151, −2.2667]
  (costs [0.054197, 0.103657]). G-PSEUDO passed (f_H2 0.0256). So `BEYOND-COSTLIER`.
- `LOW-POWER`: frozen p_beyond_at_1.30 = 0.000113 (s_D 0.1798, D 39; h2_reachable_at_1.30 false). At the observed
  effect (2.2448 on the mirrored side) N1's `power_figures` gives 1.000000 (EXPLORATORY, dated 2026-11-02).
- Gates on F: G-ID1 and G-ID3 max |Y| = 0.0 on 98–195; G-BOOT 0.0 for E, M, R, T. Every other gate reads D, C, 0–97
  or the job side by rule and equals the discovery value. Every gating gate passes.
- Absolute mean-ablation costs beside θ_M: c_F(band_mean) 0.008710 [0.006015, 0.011207]; EM_mean geometric mean
  c_F 0.123293 (draws 0.104758–0.148984). On D: 0.005255 and 0.134953. θ_M's D-to-F systematic term is 0.5955.
- The full map: `JOURNAL.md` (S3 entry), `GRID.md` (§11's grid, Table 1, every r_d), `CLAIMS.md` (C1–C17),
  figures `studies/realizednull/figures/F1`–`F5` (PNG and PDF).

## State

- **Branch:** `science/realizednull` in the worktree `/Users/abaybektursun/projects/interp_research-realizednull`.
- **Tags:** unchanged. `realizednull-freeze-v1.0` = `0f0384c8`; `realizednull-code-v1.1` → `a8643343`, the commit R2
  was launched from.
- **G-SEAL:** sha256(`thresholds.json`) = `abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3`, committed
  by `bdc0f4b85`. The unblind checked it, then the 229 run-file hashes, then `thresholds.json` against
  `discovery.json`, before reading `sealed/`.
- **S3 commits:**
  - `7b064f079`: journal, `GRID.md`, `CLAIMS.md`, F1–F5, `verdict.json` (sha256 `63663941…af97`), `registry.json`
    (`eda3a87c…a82a`), `exploratory.json` (`12d24707…efef5`), `sealed/window_nll_confirm.jsonl`, and 11 sealed
    sample files (the 7 that `verdict.json → samples` banks, plus `em_s3`, `topenergy32`, `topenergy32_mean` and
    `topsigma32_mean`, which the sample check opened).
  - `1aa1bb792`: merge of `science/realizednull-q14` (session-2 code).
  - The commit holding this handoff.
- **Pytest gate after the merge:** the five-file gate gives 191 passed.
- **Untracked (leave):** `infra/pg/realizednull_provenance.json`; 205 discovery sample files; 201 sealed sample files
  and `sealed/corpus_f.json`. All are on S3 under `results/realizednull_pg1_full_a1/out/`. The sample files are
  not committed for size (about 115 MB each set), as in S2.
- **Liveness, 07:00:24Z:** `pg ps` printed "no pg-lineage instances running -> $0 GPU spend". `pg audit`: 0 running,
  1 orphan reaper, `pg-reap-i-008df0960e7fd78f2` (R2's terminated instance; it deletes itself after firing).

## Next step

1. **Critic (§9.5 step 6).** A different model reads the artifacts: the coordinator runs `result-review` on
   `studies/realizednull/results/`. The items under "Not settled" are the ones to put to it.
2. **`RESULT.md`** is written after the critic's findings land, from `verdict.json`, `GRID.md` and `CLAIMS.md`. If the
   critic changes anything, regenerate every figure and table from `verdict.json` (§9.9):
   `python3 scripts/realizednull_figures.py --verdict studies/realizednull/results/pg1_full_a1/verdict.json --out studies/realizednull/figures`.
3. **§9.5 step 7, after the critic.** `BEYOND-COSTLIER` with no M note meets §3.8's condition, so session 2 becomes
   due unless the critic changes the label.

## Session 2 standing

- Code merged: N7, N8, N9 and their tests (`a9836be56`, handoff `cc65a781e`, `studies/realizednull/HANDOFF_q14.md`)
  are on `science/realizednull` at `1aa1bb792`.
- Not rented. Nothing launched, copied or downloaded.
- The only user decision is §9.6 step 1: grant `mendeleev-box` GetObject on the four input prefixes, or approve
  the copy under `results/mdl/realizednull_q14_inputs/` (`HANDOFF_q14.md` has the copy commands).

## Not settled

1. **The band is costlier than the RT family at matched N, not costlier per unit N than energy-matched subspaces.**
   θ_F over the median N(draw)/N(band) on C: band 1, EM 0.969, EM_T 1.114; RT 0.445, RT_half 0.423, RT_all 0.440
   (C16). Every RT draw lies in one top-m* or bottom-m* eigenspace of the all-position Gram per layer (§1.2's scope
   note). Whether `BEYOND-COSTLIER` describes the band or the RT construction is the critic's first question.
2. **Mean-ablation reverses the order** (C17): RT_mean draws cost 4.2234 [3.2662, 6.0752] times band_mean (5 draws).
   Mean-ablation keeps 5% of the band's zero-ablation cost and 37% of `rt_s0`'s.
3. **θ_M sits on a thin denominator.** c(band_mean) is 0.0053 on D and 0.0087 on F; θ_M moved 25.68 → 14.16. The
   frozen rule formed θ_M because G-MDENOM did not fire on D. Both readings pass step M.
4. **The dose fit's slope interval contains 0** on F: b 1.0730 [−0.2523, 1.2857] (D: [−3.58, 1.48]). The band's
   N_eq / N(band) = 2.1254 rests on that fit and has no interval. S2's explanation (resamples with few RT_half points)
   is not checked.
5. **θ_T's tag.** `registry.json` labels `numbers.stats.T` CONFIRMATORY by data class; by §6.4 and §7 step T is not
   entered without `CONTROL-RULE`, so `CLAIMS.md` C9 tags the claim EXPLORATORY.
6. **Commands that differ from the brief.** The figures script requires `--verdict`, and its default output is
   `figures/` beside `verdict.json`; it was run with `--out studies/realizednull/figures`. Only 11 of 212 sealed
   sample files are committed (see State).
7. **Carried.** `progress.json → arms_done` lists the skipped `rt2x` arms; the S1c journal's "63 of 63" should read
   65 of 65; S2 and S3 commits carry `Co-Authored-By: Claude Fable 5.1` as the briefs asked, while the model that
   wrote them is Claude Opus 5.5.

## Resume steps

1. `git -C /Users/abaybektursun/projects/interp_research-realizednull log --oneline -4`. Expect this handoff's commit
   on top of `1aa1bb792` and `7b064f079`.
2. Run `./infra/aws_pg/pg ps` and expect no `realizednull` instance.
3. Check `shasum -a 256 studies/realizednull/results/pg1_full_a1/verdict.json`. It must print `63663941…af97`.
4. Do not re-run `--phase unblind` or `--phase discovery`. The unblinding is done; a second run would be a second
   look at F.
5. Read the S3 journal entry, `GRID.md` and `CLAIMS.md`, then start the critic step above.
