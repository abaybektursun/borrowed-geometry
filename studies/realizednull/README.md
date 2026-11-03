# REALIZEDNULL — does a null matched on the realized query perturbation price the GUTENBERG band?

**Answer.** The GUTENBERG band is not shown to be special. Deleting random twins matched on the band's summed
realized query perturbation raises wikitext NLL 0.4455 [0.4122, 0.4801] times as much as deleting the band, on
windows 98–195 over 39 draws, so the frozen tree returns `BEYOND-COSTLIER` with note `LOW-POWER` (C1, C5). Per unit
of realized perturbation the band costs what the energy-, text-energy- and spectrum-matched twins cost (0.97–1.18
of the band); the realized-matched families are the outliers at 0.42–0.45 (C16, exploratory). The label therefore
describes the realized-matched null family, not the band. GB-1's sign flip is accounted for without a special band:
the energy-matched twin perturbs the realized queries 2.33 times as much as the band and costs 2.26 times as much
(C10, C3), and the band's excess over the Haar null is almost all its mean offset (C19, C20a). Open: why the
realized-matched families cost 0.42–0.45 per unit (C18a).

Status: **closed 2026-11-02 (UTC)** on session 1; session 2 unblinded 2026-11-03 as `RUN-DOES-NOT-COUNT
(G-SCALE)`, critic pending. Decision run R2,
`results/pg1_full_a1/`, code tag `realizednull-code-v1.1`, about 2.6 `g6.xlarge` instance-h, about $2.1. Claim IDs
are rows of `CLAIMS.md`; R-numbers are sections of `RESULT.md`. Costs are wikitext NLL changes in nats per token.

## Question

GB-1, in the archived GUTENBERG program, deleted PaliGemma-3B's k = 32 consensus band (the bottom-32 eigenspace of
the q_proj consensus Gram of 24 fine-tunes) at the q_proj input of all 18 layers, on 98 windows of 512 tokens. The
band cost 0.15221 nats/token: 23.1 times a same-rank Haar subspace (0.006578), and 2.902 times less than a twin
matched on input energy E‖P h‖² (0.44175) (SPEC §0.1 item 2; per draw 2.98, 2.16, 3.57, SPEC §0.2). The two nulls
disagree in sign about whether the band is load-bearing. The salvage review of 2026-11-01 ranked this sign flip
first ([`README.md`](../../research-evaluation-fable/salvage_2026-11-01/README.md) §1 row 1, §2; gitignored).

Candidate mechanism: at a linear read site, deletion cost tracks the realized query perturbation
N = Σ_L Σ_t ‖W_q P h_t‖², not the input energy. Weight-only q_proj gain already accounted for 0.753 of the log
cost gap (SPEC §0.1 item 3). If a twin matched on N costs what the band costs, the band is not special beyond its
realized perturbation and the sign flip belongs to the energy-matched null. Refuted if the realized-matched twin's
cost ratio has an interval entirely outside [0.877, 1.140].

## Design

- [`SPEC.md`](SPEC.md), frozen by the user at `realizednull-freeze-v1.0` (`0f0384c8`), 2026-11-02T01:37:28Z.
  Later changes are dated §0.4 amendments; U1–U4 were filed after unblinding and change no verdict.
- Readout: per-window per-token wikitext NLL change for each deletion arm, paired by window (§2.1).
- Hypotheses (§1.2): H0, the GB-1 sign is an artifact (θ_E or θ_M interval below δ = 1.1404); H1 `CONTROL-RULE`,
  the realized-matched twin (RT) prices the band (θ_R interval inside [0.877, 1.140]); H2 `BEYOND`, θ_R entirely
  outside that interval and the band outside the RT prediction interval (H2a cheaper, H2b costlier).
- Fixed sequence E → M → R → T, α = 0.05 per step. Windows C = 0–63 build the twins, D = 64–97 set thresholds and
  power, F = 98–195 stay sealed; the thresholds sha256 was committed before F was synced and unblinded once (T12).
- Arms: band; 40 energy-matched twins (EM), zero and mean; 40 RT; 40 text-energy-matched (EM_T); spectrum-matched,
  Haar, RT_all, RT_half, anchors. Session 1 on PaliGemma-3B; session 2 on the Qwen2.5-14B census core (§3.8).

## Result (session 1, run R2)

- GB-1's sign reproduces on fresh windows: θ_E = 2.2574 [2.1008, 2.4229], 40 EM draws (C3, R1). θ_M = 14.1560
  [11.0043, 20.1917] (C4), over a band_mean cost at the Haar_mean floor (C20, C20a). H0 is refuted.
- θ_R = 0.4455 [0.4122, 0.4801], 39 RT draws, below 1/δ = 0.8769 (C5). The band's log cost, −1.7823, lies above
  the RT prediction interval [−2.9151, −2.2667] (C6). Label `BEYOND-COSTLIER` (C1). H1 is refuted.
- `LOW-POWER` is the frozen power at H2's registered cheaper-side size, p_beyond_at_1.30 = 0.000113 (C7). At the
  observed effect the same formula gives 1.000000 (C7a, exploratory).
- N(EM)/N(band) = 2.3297 on C lies inside θ_E's interval: the registered `MECHANISM-EXPLAINS` cell (C10, R2,
  exploratory).
- Cost per unit of realized perturbation, relative to the band: EM 0.966, EM_T 1.110, spec 1.183; RT 0.445, RT_all
  0.440, RT_half 0.423; Haar 0.215 (C16, R4, exploratory).
- At layers 1–13 RT frames carry 0.05–0.10 of their weight on the top Gram eigenvector, against 0.18–0.53 for the
  band (C18). Within a family this weight does not order the draws (Spearman ρ 0.03 for RT; C18a).
- Mean-ablation keeps 5.2% of the band's zero-ablation cost (0.008710 of 0.168254), so 94.8% is its mean offset;
  a mean/variance split does not make cost per unit uniform (C19, R5). The dose slope interval contains 0 (C11).
- A different model recomputed every verdict number; none differs ([critic review](critic_result_review_2026-11-02.md)).

## Meaning

- The sign flip needs no special band. Against the energy twin, the twin's 2.26-fold cost matches its 2.33-fold
  realized perturbation (C3, C10). Against the Haar null, the band's excess is its mean offset: with the mean
  restored, band_mean costs 1.03–2.06 times the three Haar_mean draws on F (C19, C20a).
- Decided: the frozen label stands, but §1.1's action for it (a finding about fine-tuning geometry) is not taken;
  the critic found it does not follow from the artifacts (F-1). Session 1's verdict stands alone with one family.
- RT differs from the band in two measured ways: little top-eigenvector weight at layers 1–13 (C18), and a mean
  term priced at 0.29 of the band's per unit (C19); mean-ablation keeps 37% of `rt_s0`'s cost against 5% of the
  band's (C17). Neither is shown to cause RT's low cost per unit (C18a, C19).
- Not explained: why cost per unit is 0.42–0.45 for the RT families and 0.97–1.18 for the band and the twins.

## Session 2

Qwen2.5-14B, object O3, on vast.ai RTX A6000 rentals (R7). The first attempt stopped at its smoke under §6.6 by
analogy (amendment U4, C22). The relaunch under amendment U5 ran the smoke and the full cell (3.13 h); session 2
cost $2.994 of vast credit and 5.77 GPU-billed hours. Unblinded once on 2026-11-03: **`RUN-DOES-NOT-COUNT
(G-SCALE)`** (C23). G-SCALE reads 4.1290 on D against the frozen floor of 5, as predicted from GB-3's banked NLL
(C24). G-GEN rejects all 40 RT and all 40 EM_T draws on D (0.914–0.948 against 0.95–1.05), so θ_R and θ_T are not
formed and §11 row 15 reads "not formed" (C25). θ_E 3.2355 [2.6546, 3.8731] and θ_M 4.2990 [3.6260, 5.2038] on F
enter no label. Exploratory and not counted: the 40 RT draws cost 0.3589 of the band on F, against session 1's
θ_R 0.4455 (C26). Two design misses: G-SCALE's floor was frozen before it was computed at 14B, and no 14B G-GEN
calibration was run. Session 1's verdict stands alone. Figures `figures/q14_F2`, `q14_F3`, `q14_F5`.

**Dated correction, 2026-11-03 (S5d critic, [`critic_session2_2026-11-03.md`](critic_session2_2026-11-03.md)).** The
critic recomputed every session-2 number from the artifacts; all reproduce. Two sentences above say more than the
artifacts support. (1) "the 40 RT draws cost 0.3589 of the band on F, against session 1's θ_R 0.4455" gives one
split. On D the same ratio is 0.9053, inside H1's cell [0.877, 1.140]. Over contiguous 34-window blocks of windows
0–195 it runs from 0.16 to 1.02, and EM/band from 1.58 to 8.07. Neither split's value replicates session 1 (C27).
(2) "as predicted from GB-3's banked NLL": the run reproduced GB-3's NLL sums on windows 0–97 exactly, so the band's
and Haar s0–s2's costs on D were known before the run. Only the new Haar draws s3 and s4 could have moved the value.
It is a reproduction check, not a held-out prediction (C24). With G-SCALE passing, the frozen tree would have
stopped at `RT-DOES-NOT-COUNT (G-DRAWS:R)` (C28). The status line's "critic pending" is closed by this review. The
figures now carry the label and "the run does not count".

## Next

Successor hypothesis, not yet pre-registered (RESULT.md, "Successor questions" item 1): deletion cost tracks the
change in attention logits, Σ_{t,s}(δq_t·k_s)²/d_h per head, rather than ‖δq‖². Measurement: one forward pass over
windows 0–63 recording keys for the banked bases, about 0.1 GPU-h; the ablation costs already exist. Prediction:
cost per unit of this quantity is uniform within ×1.3 across band, EM, EM_T, spec, RT and Haar on the banked D
costs. **Refuted if** RT's cost per unit of it stays at or below 0.6 of the others. Exploratory, since D and F have
been seen. Items 2–4 of that section list the other successors.

## Directory map

| path | purpose | status |
|---|---|---|
| `README.md` | narrative entry point and this map | current |
| `RESULT.md` | the result: verdict, R1–R7, grid summary, threats, critic findings, successors, spend | current |
| `CLAIMS.md` | claims record, C1–C26, one line per load-bearing claim with status tag and artifact key | current |
| `GRID.md` | SPEC §11 grid filled at unblinding, Table 1, every per-draw ratio | current |
| `SPEC.md` | pre-registration; §0.4 holds the dated amendments, U1–U4 after unblinding | frozen |
| `JOURNAL.md` | dated record of every milestone, never backfilled | process log, append-only |
| `HANDOFF.md` | state after S5c: session 2 unblinded, critic (S5d) next, successor | current |
| `critic_result_review_2026-11-02.md` | different-model result review, F-1 to F-10, copied unchanged | closed; carried into RESULT.md, CLAIMS.md, SPEC U1–U3 |
| `critic_2026-11-01.md` | pre-freeze critic's AMEND report (12 findings) on the SPEC draft, applied in SPEC §0.4 | process log, closed |
| `gpu_selection_2026-11-01.md` | GPU and price comparison before the runs; source of every dollar figure | process log, closed |
| `HANDOFF_job.md` | S1d handoff: PG1 job code (N3) integrated with N1 | process log; superseded by `HANDOFF.md` |
| `HANDOFF_q14.md` | session-2 code handoff (N7–N9); first hand computation of G-SCALE 4.13 | process log; superseded by `HANDOFF.md` and `results/q14_gscale_prediction/` |
| `S4_staging.md` | S4b staging log of session-2 inputs, before any rental | process log; superseded by `HANDOFF.md` |
| `figures/` | session 1: F1–F5 (PNG, PDF) with the closeout titles; session 2: `q14_F2`, `q14_F3`, `q14_F5` (F1, F4 not formed) | current |
| `results/pg1_full_a1/` | decision run R2: `verdict.json`, `registry.json`, `exploratory.json`, `thresholds.json`, `arm_stats.json`, `closeout_2026-11-02.json` | current; the verdict rests on it |
| `results/pg1_smoke_a1/` | run R1, the smoke | closed |
| `results/pg1_gencal_a1/` | Gram-only G-GEN calibration; read no ablation cost | closed |
| `results/q14_smoke_a1/` | session-2 smoke, cut off at 2 h | closed, incomplete |
| `results/q14_smoke_a2/` | session-2 smoke of the U5 relaunch, windows 0–7; G14-PRE on 0–7 equal to GB-3 | closed |
| `results/q14_full_a1/` | session-2 full cell: `verdict.json` (`RUN-DOES-NOT-COUNT (G-SCALE)`), `thresholds.json`, `exploratory.json`; of `sealed/`, the per-window file, `corpus_f.json` and the 10 checked samples are tracked | current; critic pending |
| `results/q14_gscale_prediction/` | G-SCALE on GB-3's banked per-window NLL: script, input, `gscale.json` (4.129) | closed; the prediction landed (C24) |
| `results/q14_construct_timing/` | laptop timing of the CPU construction that set U5's placement rule | closed |

**Map update, 2026-11-03 (S5d).** Added: `critic_session2_2026-11-03.md` (the session-2 critic, findings F-1 to
F-8; closed) and `results/q14_critic/` (the critic's scripts and their JSON outputs: `recompute.json`,
`gate_failures.json`, `windows.json`, `sample_check.json`; closed). The "critic pending" status of
`results/q14_full_a1/` and the `HANDOFF.md` row's "critic (S5d) next" are closed: `HANDOFF.md` now records the study
as closed on both sessions.

The five process logs stay at their paths because other records cite them there: `JOURNAL.md` cites the two
`HANDOFF_*` files; `HANDOFF.md` and the operations record cite `S4_staging.md`; SPEC and RESULT cite the GPU
report; SPEC §0 names the pre-freeze critic report as `realizednull_critic.md`, its scratchpad name.
