# BUILD_NOTES_e2 (builder-E2, branch research/inst-e2, 2026-11-03)

## What was built
- `infra/pg/instruments_e2.py`: PresencePenaltyProcessor (1.5 off every generated id's logit; prompt excluded) and penalty_gate. onset (first, second = first + stride), checked against rep_flag on every call, plus onset_gate. accuracy, rankings (|·| for D, A, P; signed variants), overlap, stability, looping_labels, kl_match (bisection over log c, ≤ 12 evaluations), nll_kl, kaplan_meier(_median), heldout_windows, power_halfwidth, selfcheck.
- `infra/aws_pg/jobs/instruments_e2.py --stage rank|collateral|pilot|gen [--arm]`. Every stage first runs: the problem check, the template, known_weights (asserted), the penalty/detector/onset unit gates (asserted), the identity forward, known_logits, and E applied once as the failing input. rank: A0 re-scored, teacher-forced with hooks, Δa and its halves, the sets, R_norm and R_KL, 500 held-out windows, the KL bisection; bank `rank/rankings.npz`. collateral: NLL and KL for 9 arms × 500 windows. pilot: base, E and E_shift; room, positive control, power. gen: one arm × 300 problems. Records, samples and metrics are written after every batch.
- `scripts/build_items_e2.py` → `inputs/e2_items.json` (sha256 `5e297bc722a3…`). It holds 300 problems (first 200 = SPEC2's, with gold), u round-tripped, E, E_shift, D, R, every input's sha256, and known numbers: A0 rep 134; looping/productive positions 301,827/515,421; SPEC2's top-20 last-position logits on the 54-token first prompt. Overlap with E: D 49, R 4, E_shift 9 of 128.
- `scripts/verdict_e2.py`: 12 gates with 11 `--failing-input` modes, R1–R6, H_boring, power, stability, recovery, A3/A4 numbers; exits 0/1/3/4/5. `scripts/figures_e2.py`: fig_e2 panels a–d. Manifests `infra/aws_pg/steps/instruments_e2_m{1,2,3}.json`. Dry run `jobs/instruments_dryrun_e2.py`.

## Dry run, printed lines verbatim
`python -m infra.aws_pg.jobs.instruments_dryrun_e2 --out studies/instruments/results/e2/dryrun/job` (tiny Qwen3.5, CPU). The job's own per-stage COUNT/GATE lines are omitted.
```
PASS selfcheck {"penalty": [1.5, 1.5, 1.5, 1.5, 1.5, 1.5], "onset": {"planted": [100, 110], "expected": [100, 110], "shuffled": [null, null]}, "kl_match_steps": [8, 8, 12]}
PASS accuracy on three fabricated answers (right, wrong, no box after </think>): [True, False, False]
PASS rankings on fabricated activations: P64 = the planted 8 per block; signed(+u) recovers 0, signed(-u) 16 of 16
GATE known_weights | known_logits | identity_restore | penalty | detector | onset (job, every step): pass (failing input fails)   [six lines, one per gate]
GATE kl_match (job, rank): pass (failing input fails)
GATE room (job, pilot; random weights): FAIL (failing input fails)
GATE positive_control (job, pilot; random weights): FAIL (failing input fails)
PASS rank: a0 rep 4 (known 4), positions 200/370; KL bisection converged in 6 steps (KL_P64 1.182e-04, R_norm 1.493e-04, R_KL 1.160e-04, c 0.8781); recovery P64 and E 0 of 16; E formula vs released [0.000244140625, 0.000244140625]
PASS pilot and gen: {"base": 12, ... "R_KL": 12} answers; processor order ['PresencePenaltyProcessor', 'TemperatureLogitsWarper', 'TopKLogitsWarper', 'TopPLogitsWarper']
PASS the job stops at the known_weights gate on an altered base hash, before any work
PASS manifests: m1 rank, collateral, pilot, gen base, E, D; m2 ['A', 'P16', 'P64']; m3 ['P256', 'R_norm', 'R_KL']; every step parses and passes check_args
PASS verdict without the pilot: exit 5, nothing written
PASS verdict on the dry bank: exit 4, gates failed ['room', 'positive_control']
PASS verdict on the planted bank: exit 0; gates known_number pass, ..., samples pass, recovery pass; every failing input fails; R per arm equals the planted values
  planted RULE R1: 0.750 [0.500, 1.000] -> read (R_E's interval above 0.15)   (R2 0.889 not separated; R3 0.500 holds; R4 0.583 refuted; R6 0.167 not separated)
PASS verdict without gen_R_KL: exit 5; R6 'not read', R2 'not separated'
PASS verdict exits 1 when a step's banked failing input did not fail (gen_base penalty)
PASS verdict failing inputs (11): known_logits_E -> known_number fails, exit 3; weights_blocks_below ... samples_drop -> samples fails, exit 4
INSTRUMENTS_DRYRUN_E2_OK
```
Lines marked `...` are shortened here. The full lines, including the inputs and collateral lines, are reprinted on every run. Planted verdict and figure: `results/e2/dryrun/job/verdict_planted/`, `results/e2/dryrun/figures/fig_e2.png`.

## Budget per manifest (SPEC2: 873 s per 200 answers per arm at 4,096 → ×2 cap ×1.5 problems = 2,619 s = 43.7 min per arm; 7.3 min per pilot batch; 2.5 min load per step; §4.6's 6 min rank and 12 min collateral; then ×1.5)
- m1: 6 + 12 + 3 × 7.3 + 3 × 43.7 + 6 × 2.5 = 186 min expected → **280 min**.
- m2 and m3: 3 × 43.7 + 3 × 2.5 = 138 min expected → **210 min** each.
- Total expected 7.7 instance-hours; budgets total 11.7 h.

## Deviations (builder's readings)
1. E is built by the formula (`edit_columns`, strength 6, u from abar.npz), as §4.2 says for every arm. SPEC2's A1 was the released tensor. rank reports the difference (`E_formula_vs_released`): on the tiny model it is ≤ 2.4e-4, one bf16 step.
2. D, A, P16, P64 and P256 all use strength 6; §4.2 names a strength for E only.
3. R_KL = R_norm's columns at c × R_norm's per-block strengths, with c found by bisection over log c. This is one scale factor for the block pair, so R6 compares two arms that differ only in scale.
4. Failing inputs the spec lists as "none" now have one: room uses every base rep set to 1; kl_match uses a target of 1.2 × KL_P64. The positive control's failing input E_shift is generated as a third pilot batch (+7 min).
5. Known numbers were added: SPEC2's logits, A0 rep 134, the position counts, and u·W against u_proj (1e-5). A failure exits 3.
6. In rank and collateral, arms are swapped once per batch without hashing. Each arm then gets one hash-checked apply and one bitwise restore with the identity forward.
7. The tiny dry-run model has 4 blocks, so the failing input "blocks one below" exists. The detector gate drops SPEC2's "fires on ≥ 1 pilot answer" clause; room covers that case.
8. m1's collateral, pilot and gen steps read `/work/out/rank/rankings.npz` on the instance. m2 and m3 read it from S3.

## Open questions
1. The positive control's pilot failing input depends on the data. On 50 problems the paired SD of rep flags is about 0.65, so a null arm reaches R ≥ 0.10 in roughly 13–20% of runs. E_shift also shares 9 of 128 columns with E. If E_shift does not fail, the verdict exits 1, and the coordinator decides.
2. m1's budget (280 min) is above §4.6's 240. The 1.5× budgets total 11.7 h against the study cap of 12 GPU-h, which E1 and E3 also draw on.
3. Inputs must be uploaded before m1 (sha256 asserted in-job): `e2_items.json`, `A0.jsonl` (SPEC2 generations), `abar.npz`, `edit_edit.npz` → `s3://pg-lineage-769063704696/results/instruments/e2/inputs/`. Prefixes chosen for m2 and m3: `results/instruments/e2/1_m2` and `1_m3`.
4. If the power rule fires (half-width > 0.08), moving to 500 problems needs rebuilt items (`DRAW.n_problems`). The job reads n from the items.
