**Yes: session 2's registered label stands as the frozen tree's output, `RUN-DOES-NOT-COUNT (G-SCALE)`, and every number S5c reported reproduces (276 of 276 checks). G-SCALE reads 0.021975 / 0.005322 = 4.1290 on D = windows 64–97 against the floor of 5. The exploratory RT/band ratio is not stable across windows: over contiguous 34-window blocks it runs from 0.16 to 1.02, and D (0.905) is the highest block inside windows 0–97. So the F value 0.3589 is not a replication of session 1's θ_R 0.4455. README and GRID row 15 quoted the F value alone; both now carry a dated correction.**

Reviewer: session-2 critic S5d, Claude Opus 5.5, 2026-11-02 local (UTC 2026-11-03). Read-only on the run artifacts. Every recomputation used my own code, committed under `studies/realizednull/results/q14_critic/`: `critic_lib.py`, `recompute.py` → `recompute.json`, `gate_failures.py` → `gate_failures.json`, `windows.py` → `windows.json`, and `sample_check.py` → `sample_check.json`. The code does not import the analysis script, except in `gate_failures.py`, which deliberately runs the frozen gate code. The S5c executor's commits also carry an Opus 5.5 line. This review is therefore a separate agent instance, not a different model in the sense of CLAUDE.md provenance rule 3.

---

## 0. Snapshot

- Worktree `interp_research-realizednull`, branch `science/realizednull`, HEAD `edf1e3840` at the start. Job commit `38b12cd93`. Analysis commit `0b11850ab`, dirty only with untracked files.
- **G-SEAL holds.**
  - `shasum -a 256 thresholds.json` gives `125d1c04…b380`. That value is on a line added to `JOURNAL.md` by `81c7dd57f` (2026-11-02T23:56:42Z).
  - The `thresholds.json` stored in `da55dae2d` and in `81c7dd57f` hashes to the same value.
  - No `q14_full_a1/sealed/` path exists in the tree at `81c7dd57f`.
  - The journal records the sealed sync at 00:01:07Z, after the seal. The unblinding commit `edf6d394c` is at 00:19:40Z.
- **Hashes match HANDOFF and CLAIMS:** `verdict.json` `511e9bd8…ac0f`, `registry.json` `82dffb4d…5721`, `exploratory.json` `af7fe8e6…75ed`, `sealed/window_nll_confirm.jsonl` `435ef916…e5b4`.
- **Manifest.** All 434 local run files match the sha256 values in the committed `_done.json`. That includes the 400 untracked sample files. The one file absent locally is `banks.npz`, which stays on S3 (`recompute.json → manifest`). So the untracked samples are covered by a committed hash list.
- **Read order:** spec §6–§8 and §11, then the artifacts, then the S5b/S5c journal entries, then GRID, CLAIMS, RESULT, README and HANDOFF.

## 1. Recomputed numbers (`results/q14_critic/recompute.json`; every row "reproduces")

Costs are per-token wikitext NLL changes in nats per token. C = 0–63, D = 64–97, F = 98–195.

| quantity | recomputed | claimed (S5c) | artifact |
|---|---|---|---|
| every arm's cost on D and F | max abs diff 0.0 vs `verdict.json` | — | `arms`, `families` |
| label; notes; stopped_at | `RUN-DOES-NOT-COUNT (G-SCALE)`; []; RUN (own run-gate tree) | same | `label` |
| G-SCALE on D | 0.021975 / 0.005322 = 4.129032 | 4.12903 | `gates.G-SCALE` |
| G-SCALE-form ratio on F (not a gate) | 0.023248 / 0.004259 = 5.4586 | 5.4586 | — |
| G14-PRE largest ppl rel (topsigma32); none | 6.738e-4; 2.424e-4 | 6.74e-4; 2.42e-4 | `gates.G14-PRE` |
| G14-PRE band ΔNLL; E/C | 0.0241297 and 5.516049, equal to GB-3's banked per-window file to 2e-17 and 3e-15 | 0.0241297; 5.51605 | — |
| NLL sums on 0–97 vs GB-3's per-window file (`q14_gscale_prediction/v1abl_window_nll.json`) | equal on all 98 windows for the 10 checked arms and em_s3–s5 (max abs diff 0.0) | "bit for bit" | — |
| G-ID1 / G-ID3 on 0–97 and on 98–195; G-ID2 | 0.0 / 0.0 / 0.0 / 0.0; 0.0 (band_dup equals band on all 196 windows) | 0.0 | `gates.G-ID*` |
| G-POS | c_D(topenergy32) 2.95678 against 10 × 0.005322 = 0.05322 | same | `gates.G-POS` |
| G-MEANPOS | 0.63150 against max(0.1, 0.03779) = 0.1 | same | `gates.G-MEANPOS` |
| G-MDENOM | c_D(band_mean) 0.015323 [0.010226, 0.020787]; Haar_mean max 0.003779; does not fire | same | `gates.G-MDENOM` |
| G-GEN:rt / emt / rt2x / rthalf | rejects 40 of 40 (0.9322–0.9475, median 0.9403) / 40 of 40 (0.9142–0.9332, median 0.9256) / 3 of 3 (0.9277–0.9347) / 0 of 3 (0.9692–0.9712) | same | `gates.G-GEN:*` |
| G-MATCH on C, rt / emt | 0.9952–1.0048 / 0.9951–1.0049; 0 rejected | same | — |
| G-DRAWS E, M, R, T | 40, 40, 0, 0; validity equals `families.<f>.D.valid` | same | `gates.G-DRAWS:*` |
| θ_E on F | 3.2355 [2.6546, 3.8731]; log-t [3.1273, 3.3475]; sd ln r 0.1064; leave-one-out 3.2161–3.2571; 0 degenerate | same | `numbers.stats.E` |
| θ_M on F | 4.2990 [3.6260, 5.2038]; log-t [4.1651, 4.4372]; sd 0.0989; leave-one-out 4.2805–4.3213 | same | `numbers.stats.M` |
| bootstrap with an independent stream (seed 7, draws first) | θ_E [2.6526, 3.8930]; θ_M [3.6358, 5.1961] | — | — |
| θ_E, θ_M on D | 7.5844 [5.8585, 10.6289]; 6.3905 [4.8807, 9.1539] | same | `discovery_statistics` |
| \|ln θ_F − ln θ_D\|, E / M | 0.8519 / 0.3964 | same | `systematic` |
| rt/band over all 40 draws, F / D | 0.3589 (sd 0.3009, 0.1714–0.6930) / 0.9053 (sd 0.148, 0.670–1.334) | same | — |
| emt/band, rt2x/band, rt_zt/band_zt, rt_mean/band_mean, rthalf/band (F / D) | 3.3219/7.7764, 0.9358/2.2587, 0.3894/0.8527, 0.5474/0.7346, 0.2011/0.4885 | same | — |
| §7 table on F, against `band`: spec, em_zt, haar, spec_mean, haar_mean | 3.0655, 2.9382, 0.1277, 1.6694, 0.0681 | same | `exploratory.F.table` |
| cost per unit N on F (D): EM, EM_T, spec | 0.6077 (1.4245), 0.6219 (1.4557), 0.7601 (1.7725) | same | — |
| cost per unit N on F (D): RT, RT_half, RT2x, Haar | 0.3594 (0.9066), 0.4025 (0.9779), 0.4684 (1.1306), 0.5612 (0.9236) | same | — |
| band mean-offset share, F / D | 0.4617 / 0.3027 | same | — |
| w_top1 (layers 1–47, C), within-family Spearman vs per unit on F | band 0.231, spec 0.198, EM 0.147, EM_T 0.145, RT 0.024, RT_half 0.012, Haar 0.006; ρ EM −0.068 (p 0.68), EM_T −0.171 (p 0.29), RT −0.329 (p 0.038) | same | — |
| em/band by block (0–31, 32–63, 64–97, 98–130, 131–163, 164–195) | 6.623, 3.123, 7.584, 3.878, 1.638, 3.800; band 0.0282, 0.0224, 0.0220, 0.0254, 0.0191, 0.0252 | same | — |
| session 1 beside: G-SCALE D / F-form, θ_R, θ_T, per unit EM/EM_T/spec/RT/RT_half/Haar, mean-offset share | 17.41 / 20.33, 0.4455, 3.1947, 0.966/1.110/1.183/0.445/0.423/0.215, 0.948 | same | `pg1_full_a1/verdict.json`, `closeout_2026-11-02.json` |

**The comparison code can fail.** My first pass flagged 9 differences: em_zt, spec_mean and haar_mean. They came from my own error. The §7 table (N5 `p_table`) divides every arm by `band` under zero-ablation, mean-ablation arms included. I had divided by each arm's own-operation comparator. With the table's comparator, all three reproduce.

---

## 2. Findings, ranked by severity

### F-1 (high, reading). The exploratory RT/band and θ_E change with the window block by more than the D-to-F gap; F's 0.3589 is not a replication of session 1

Evidence (`results/q14_critic/windows.json`, all EXPLORATORY):

- **Top windows on D.** The five costliest band windows are 87, 90, 93, 91 and 95, all within 87–95. They carry 42.9% of the summed band cost over 34 windows.
  - Removing them raises RT/band from 0.9053 to 1.0867 and EM/band from 7.5844 to 9.4511.
  - Removing the top five RT windows gives 0.8984. Removing the top five EM windows gives 0.8468.
  - So the D-to-F gap does not come from those windows. Removing them widens it.
- **Top windows on F.** The five costliest band windows are 185, 100, 184, 110 and 178. They carry 15.5% of the summed band cost over 98 windows.
  - Removing them gives RT/band 0.3387 and EM/band 3.2002.
  - Removing the top five by RT or by EM gives RT/band 0.2945 or 0.3055.
- **Rank agreement within a split.** Over windows, Spearman ρ between band ΔNLL and the RT draws' mean ΔNLL is 0.473 on D and 0.341 on F. Each split has 4 windows where the band's ΔNLL is negative.
- **Every contiguous 34-window block over 0–195 (163 blocks).**
  - RT/band, as the ratio of mean costs, spans 0.162–1.023. EM/band spans 1.58–8.07.
  - The two move together: Pearson r of the logs is 0.981 over the overlapping blocks. This is descriptive only, since overlapping blocks are not independent.
  - Both maxima are at the block starting at window 70. The minima are at the blocks starting at 128 and 129.
  - Inside 0–97, RT/band spans 0.27–0.92, and D is the top block. Inside 98–195 it spans 0.16–0.48.
  - In 34 of the 163 blocks at least one RT draw has a non-positive cost, so a geometric mean is not defined there.
- **Window bootstrap against block spread.** The window-bootstrap decision intervals of θ_E on D, [5.8585, 10.6289], and on F, [2.6546, 3.8731], do not overlap. Threat T6 (adjacent windows share articles) is realized at 14B.
- **Per-unit ordering.** The claim is that the band costs more per unit N than every other family, i.e. all seven families read below 1.
  - On F it holds: EM 0.608, EM_T 0.622, spec 0.760, RT 0.359, RT_half 0.402, RT2x 0.468, Haar 0.561. It still holds with the top five windows removed by band, by RT or by EM.
  - On D it fails: EM 1.425, EM_T 1.456, spec 1.773 and RT2x 1.131 are above 1; RT 0.907, RT_half 0.978 and Haar 0.924 are below.
  - With D's top five band windows removed, six of seven families are above 1. Haar reads 0.994.
  - RESULT R7's "RT cheapest on both splits" holds on the full splits, by 0.017 over Haar on D. It reverses when D's top five band windows are removed (RT 1.088, Haar 0.994).
- **Consequence.** README's Session-2 paragraph and GRID row 15 set F's 0.3589 beside session 1's θ_R 0.4455 without D's 0.9053. D's value lies inside H1's cell [0.877, 1.140]. RESULT R7 and C26 do give both splits. Dated corrections were added to README, GRID and RESULT, and claim C27 records the block numbers.

### F-2 (medium-high, design). G-SCALE's floor sits inside the 14B family's block-to-block spread; with G-SCALE passing, the tree would still stop at step R

- The G-SCALE-form ratio over the 163 contiguous 34-window blocks spans 3.26–9.39, and 65 blocks are below 5. Inside 0–97 it spans 3.88–5.71. On F it reads 5.46.
- D = 64–97 was fixed by amendment P7 before the run, so the label does not select on outcome. But whether a 14B run passes this gate depends on which 34 windows D holds.
- **Design miss 1 confirmed from git:**
  - SPEC freeze `0f0384c82`: 2026-11-02T01:37:28Z.
  - First 14B computation, 4.13, in `HANDOFF_q14.md` at `cc65a781e`: 2026-11-02T05:31:42Z.
  - The input, GB-3's per-window file, existed before the freeze.
- **Counterfactual through the frozen code** (`gate_failures.json`, cases "band cost × 1.2110"):
  - At a G-SCALE of 5.0001, the tree passes E (θ_E lo 2.6546 > δ) and M (θ_M lo 3.6260 > δ).
  - It then returns `RT-DOES-NOT-COUNT (G-DRAWS:R)`.
  - So G-GEN's miss alone already prevented any θ_R reading. G-SCALE was not the only obstacle.

### F-3 (medium, design). G-GEN at 14B: the C-fit under-matches D by 5–9%

- G-MATCH on C reads 0.9951–1.0049, so the construction hit its target on C.
- On D, the summed-N ratio is 0.9322–0.9475 for RT, 0.9142–0.9332 for EM_T and 0.9277–0.9347 for RT2x. RT_half reads 0.9692–0.9712.
- At PG1 the RT D ratio was 0.9568–0.9973 (session-1 critic F-7).
- `results/` holds only `pg1_gencal_a1/`. No 14B Gram-only calibration exists.
- **Design miss 2 confirmed:** C = 64 was set by P7 on PG1's Grams and carried to 14B unchecked.
- The boundary demonstration (`gate_failures.json`): every RT ratio at 0.951 passes, and at 0.949 fails.

### F-4 (medium, provenance). S5c's exploratory numbers rested on uncommitted scratch scripts

- The per-unit costs, mean-offset share, window blocks, Spearman ρ and w_top1 all came from scratch scripts.
- All of them now reproduce from the committed `results/q14_critic/recompute.json`.
- C26's artifact key gains a dated correction pointing there.

### F-5 (low, wording). "As S4d predicted" counts a replay as a prediction

- G14-PRE shows the run's NLL sums on windows 0–97 equal GB-3's banked per-window file exactly, for band and Haar s0–s2. So c_D(band) and Haar s0–s2 were fixed before the run.
- The "prediction" 4.129 could miss only if the new draw Haar s3 or s4 cost more than 0.005322 on D. They read 0.005073 and 0.004314.
- It is a reproduction check, not a held-out prediction.
- Dated corrections were added to README, RESULT R7 and CLAIMS C22/C24.

### F-6 (low, figures). The three q14 figures did not all carry the label and status

- Before: q14_F2's title carried the label, but its footer read `CONFIRMATORY` with no statement that the run does not count. q14_F3 and q14_F5 carried neither the label nor the status.
- **Fixed** in `scripts/realizednull_figures.py → _finish`, for a verdict whose label starts with `RUN-DOES-NOT-COUNT`:
  - The title appends the label and "(the run does not count)".
  - The caption opens with "Registered label …: the run does not count; the tree stopped at the run gates, so every number in this figure is reported only and enters no label."
  - The footer's data class reads "(the run does not count)".
  - F3's caption adds the counted draws in the fit: RT 0, RT_half 3, RT2x 0.
- Session-1 figures are unaffected, because the condition does not hold for their label.
- Only q14_F2, q14_F3 and q14_F5 were regenerated. `pytest -k figures`: 2 passed.
- F3's y-axis is still set by the fit line over 3 RT_half points whose N differs by 0.17%. S5c already stated this.

### F-7 (low, records). Labels and citations; no number wrong

- RESULT R7 cites C26 for Spearman ρ −0.07 and −0.33. C26 does not hold them; the S5c journal entry and `recompute.json → spearman_w_top1_vs_per_unit_F` do.
- The S5b journal entry writes "em_zt/band_zt 7.113". 7.113 is em_zt against `band`; em_zt/band_zt is 7.123. The journal is append-only, so the correction is in the S5d entry.
- HANDOFF's "33-window blocks" are blocks of 32, 32, 34, 33, 33 and 32 windows.

### F-8 (low). Gates and their room

- G14-PRE's ppl references (`v1abl_rows.json`) are not in the repo. They are taken as recorded in `g14pre.json`. Band ΔNLL and E/C were checked against GB-3's banked per-window file.
- The registered failing input for G14-PRE is a 0.15% ppl shift (`infra/vast/cells/test_realizednull_q14.py::test_g14pre_fails_on_a_planted_wrong_number`, 3 of 3 g14pre tests pass). On the real record it fails in one direction and passes in the other, because topsigma32 sits 6.74e-4 below its reference.
- G-ID1/2/3 read exactly 0.0. An identity hook and an uninstalled hook would both give 0.0. The positive controls run through the same hook path and fire (topenergy32 2.957 nats/token on D).

---

## 3. Gates that could not fail: registered inputs, shown failing (`results/q14_critic/gate_failures.json`)

**Part A** feeds the frozen N1 code, `gates()` then `verdict()`, the real session-2 inputs, built as the unblind builds them. Unchanged, it returns `verdict.json`'s label and every gate's pass flag. Then one edit is made at a time:

| gate | registered input (test) | edit of the real input | gate | label |
|---|---|---|---|---|
| G-SCALE | `test_scale_band_equals_haar` | c_D(band) = Haar max | fails (1.0) | `RUN-DOES-NOT-COUNT (G-SCALE)` |
| G-SCALE | `test_scale_haar_zero` | every Haar cost 0 | fails (undefined) | same |
| G-SCALE | room to pass | band × 1.2109 → 4.99996 / × 1.2110 → 5.0001 | fails / passes | / `RT-DOES-NOT-COUNT (G-DRAWS:R)` |
| G-GEN:rt | `test_gen_rejects_overfit_match` | all RT ratios 1.0, draw 0 at 1.06 | draw 0 rejected | (G-SCALE still stops) |
| G-GEN:rt | room to pass | all at 0.951 / 0.949 | passes / fails | — |
| G14-PRE | `test_g14pre_fails_on_a_planted_wrong_number` | topsigma32 ppl × (1 − 0.0015); band ppl × e^0.0021 | fails / fails | `RUN-DOES-NOT-COUNT (G14-PRE, G-SCALE)` |
| G-ID1 / G-ID3 | `test_identity_gate_rejects_leaky_hook` | Y(ident_zero) or Y(ident_mean) at window 150 + 2e-3 | fails | `RUN-DOES-NOT-COUNT (G-ID1, G-SCALE)` / `(G-ID3, …)` |
| G-ID2 | `test_id2_nondeterministic` | c_D(band_dup) = 1.03 c_D(band) | fails (0.0296) | `RUN-DOES-NOT-COUNT (G-ID2, G-SCALE)` |
| G-POS | `test_pos_control_dead`, `_nan` | topenergy32 0.05; NaN; 25 | fails ×3 | `RUN-DOES-NOT-COUNT (G-SCALE, G-POS)` |

**Part B** runs the analysis script's own `--synthetic` cases (PG1-shaped runs, both phases): G-SCALE, G-GEN one draw, G-DRAWS:R, G-ID1 on 98–195, G-ID3 on 98–195, G-ID2 and G-POS. All 7 reach their registered label, and the gate fails in each. No synthetic case exists for G14-PRE. Its cell test serves instead, as above.

---

## 4. Sample check (`results/q14_critic/sample_check.json`)

Files chosen by me, none of the ten S5b/S5c files: sealed `rt_s27`, `spec_s2`, `haar_mean_s1`; open `em_s17`, `anti32`, `rt_zt_s3`. Each file holds 3 windows (max-Y, min-Y and the common window), so 18 windows in all. All four questions hold on every window.

1. **Input.** The input is the decoded 512-token window, with no image block, `n_text` 512 and `ntok` 511.
   - rt_s27 window 100 reads " Navy was the second to adopt ironclad warships , and it app…".
   - em_s17 window 87 reads " ; nevertheless , the view that ramming was the only way to …".
2. **Targets.** Positions 0–510 are scored.
   - The 511 target strings, decoded as byte-level BPE, equal the tail of the window text. The remainder is one token (" Navy", " ;", "cl").
   - Target ids and logp_none equal those of another sample file holding the same window.
   - The max and min roles are the true argmax and argmin of Y on the split, from the JSONL.
   - The corpus array `corpus196.npy` is on S3, not in the repo, so the targets were checked against the window text instead.
   - Negative control: window 100's text against window 168's targets fails, and so does the off-by-one set.
3. **Logged value.** The logged value is the log-softmax at the target.
   - Every log p ≤ 0. p(top-1) ≥ p(target) − 1.3e-7. Where the top-1 token is the target, |ln p(top-1) − log p| ≤ 1.8e-7.
   - Σ(−log p) reproduces the JSONL NLL sum to 7.6e-5 nats per window.
   - The stored Y equals the JSONL Y to 2e-7.
   - Position 0's log p is the same under every arm (difference 0.0).
4. **A right and a wrong target per file.**
   - rt_s27, window 100 (294 of 511 right under the arm, 306 under `none`). Right: position 1, `Ġthe`, log p −2.8991 → −2.9380, top-1 `Ġthe` at p 0.0530. Wrong: position 0, `Ġwas`, −4.3661 under both, top-1 `,` at p 0.0999.
   - em_s17, window 87 (318 against 364 right). Right: position 2, `Ġthe`, −1.7107 → −1.7905. Wrong: position 0, `Ġnevertheless`, −9.4842, top-1 `Ġi`.
   - haar_mean_s1, window 141, min-Y −0.00987. Right: position 9, `ivity`, p(top-1) 0.5436.

The readout is quotable.

---

## 5. What session 2 establishes

**Established.** Session 2 establishes one registered result. The frozen §6.4 tree on the Qwen2.5-14B run returns `RUN-DOES-NOT-COUNT (G-SCALE)`. G-SCALE reads 4.1290 on D against the floor of 5, while G-ENV, G14-PRE, G-ID1–3 and G-POS pass. No step E–T enters the label, and §11 row 15 reads "not formed".

**Exploratory, entering no label.** Every other number is exploratory:
- θ_E 3.2355 [2.6546, 3.8731] and θ_M 4.2990 [3.6260, 5.2038] on F.
- RT/band 0.3589 on F and 0.9053 on D, over 40 draws that G-GEN excludes.
- The per-unit costs, whose ordering holds on F and not on D.
- The block table, which spans RT/band 0.16–1.02 and EM/band 1.58–8.07 over 34-window blocks.

**The two design misses.**
1. G-SCALE's floor of 5 was frozen (2026-11-02T01:37:28Z) before anyone computed G-SCALE at 14B. GB-3's banked NLL gives 4.13 on D, and the 14B block-to-block range straddles 5.
2. No 14B G-GEN calibration was run. C = 64 came from PG1's Grams, and at 14B every RT and EM_T draw under-matches D by 5–9%. With G-SCALE passing, the tree would have stopped at `RT-DOES-NOT-COUNT (G-DRAWS:R)`.

Session 1's verdict stands alone with one family.

## 6. Disposition

| finding | home |
|---|---|
| F-1 | dated corrections in README (Session 2), GRID (row 15), RESULT (R7); CLAIMS C27 |
| F-2, F-3 | this report; CLAIMS C28; HANDOFF (study closed) |
| F-4 | CLAIMS C26 dated correction (artifact key `results/q14_critic/recompute.json`) |
| F-5 | dated corrections in README, RESULT R7, CLAIMS C22/C24 |
| F-6 | `scripts/realizednull_figures.py`; q14_F2, q14_F3, q14_F5 regenerated |
| F-7 | dated correction in RESULT R7; S5d journal entry |
| F-8 | this report |

**Reviewer's own errors:** the comparator error described in §1, found and corrected before any number was written down. A first sample-check pass compared every window with `none`'s file, which holds only the common window. That flagged 12 windows falsely. The check now compares against any other file holding the window.
