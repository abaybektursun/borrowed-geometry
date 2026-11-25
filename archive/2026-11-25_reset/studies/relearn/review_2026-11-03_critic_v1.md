# RELEARN SPEC v1 — critic read 1 (2026-11-02)

Read: `studies/relearn/{SPEC,GRID,CLAIMS,README}.md` at `a59e6be54` (worktree `interp_research-relearn`, branch
`science/relearn`). No operations note is committed under `infra/aws_pg/operations/relearn/`. Standard: research-spec
"Definition of done" and "Refuse"; repo CLAUDE.md "Before any compute", "Instruments and controls". Inputs used only to
cross-check: scratchpad `audit.md`, `literature.md`, `design.md`. Anything from `research-evaluation-fable/` is marked
second-hand. JSON was read with `python3 -I`; S3 was checked with `aws s3 ls` only (no object downloaded).

Severity. BLOCKS-FREEZE: as written, a frozen verdict can come out wrong, cannot be computed, or breaks the task's own
deviation rule. FIX-BEFORE-S-A: an executor would hit the gap, or an instrument check is weak; the fix changes no
threshold or label and can go in as a dated pre-data amendment. NOTE: worth doing, not load-bearing. Counts: 10
BLOCKS-FREEZE, 13 FIX-BEFORE-S-A, 10 NOTE.

## BLOCKS-FREEZE

**B1. P-FLOOR retrains FLOOR alone on re-filtered windows after every π0 arm has trained (SPEC 268-269, 346-350, 298).**
The S-B queue trains ROBOT-HOP, SHUFFLE, AFFINE and LAST3 first; G-FLOOR is read afterwards in `--phase discovery`. If
G-FLOOR fails because MMLU text leaked, the π0 arms keep the leaked windows and only FLOOR gets clean ones. That lowers
S's zero and raises S(ROBOT-HOP), which favours RECOVERABLE. Data parity is also broken (§4 line 197).
Fix: "S-B trains FLOOR (4M, 16M) and PARENT (4M, 16M) first. G-FLOOR and G-IDENTITY (b) are read before any ROBOT-HOP
or VLM-HOP 4M/16M run starts. After P-FLOOR, every later arm uses the rebuilt windows, and J3 and J5 are rerun on them.
G-DATA asserts that every job's rung token-array sha256 equals the manifest's."

**B2. The primary instrument has no known number, and G-PRE (a) cannot see a broken π0 extraction (SPEC 217, 287, 44).**
The ROBOT-HOP band 25.18 ± 1.0 = [24.18, 26.18] contains FLOOR's 24.33, so a decoder that floors still passes. G-PRE
also runs R2 in the swap-back shell, not R1 in the OWN-EMBED shell. PCR already ran `text_eval.mmlu_cloze` on the π0
OWN-EMBED shell (`infra/aws_pg/jobs/policy_content_readout.py:10-11, 196`). Its per-item banks exist:
S3 `results/pcr_full/out/policy_content_readout_banks.json` (11,389,151 B, 2026-06-19). Second-hand (dossier
`cluster4.md:186-194`): base 41.80, floor 24.60, π0 24.16. Fix: "Before freeze, recompute the PCR R1 per-item vectors
for base, floor and π0 from that artifact. Add G-PRE (c): budget-0 R1 for PARENT, FLOOR and ROBOT-HOP matches PCR's
per-item vector on ≥ 97 % of items, with accuracy within 0.5 point. G-PRE (a) also requires ≥ 97 % per-item agreement
with VLAT's `per_item` arrays." Those arrays are banked in `retention.json`.

**B3. The room check measures the wrong quantity, and noise alone moves θ_low from 0.30 to about 0.60 (SPEC 236-240).**
The verdict's S subtracts FLOOR at the same rung. The check instead reads FLOOR@1M's level in S₀ units. That level
says nothing about whether S's interval has room. Hand computation: PCR gap 0.172 (second-hand), D n = 6,589, and
FLOOR@0 and FLOOR@1M answering items independently give hw_FLOOR ≈ 0.086 and 3·hw = 0.258. The check then passes only
if S₀(FLOOR@1M) ≤ 0.042, and noise alone exceeds that with P ≈ 0.17. A 0.9-point FLOOR wobble (S₀ = 0.052) gives the
re-choice interval [0.31, 0.88] and θ_low ≈ 0.60. Fix: "Room: hw_S = the D half-width of S_D(VLM-HOP, 1M), computed
against FLOOR@1M and PARENT@1M and scaled by √(6589/7453). Pass if θ_low ≥ 2·hw_S and 1 − θ_low ≥ 2·hw_S. Otherwise
θ_low = 2·hw_S, once, with a dated note. If 1 − 2·hw_S < 2·hw_S, every step-1 label carries ROOM-NARROW."

**B4. G-SAMPLE for F is written after the verdict that reads it (SPEC 246, 356-357; GRID G15).**
Step 1 is DNC when G-SAMPLE fails, and GRID G15 covers "D and F". But S-C runs `--phase unblind` first and opens the F
samples afterwards. So the step-1 label is DNC by construction, or the executor improvises. Fix: "S-C step 2: open the
F sample files (per-item, no aggregate); journal G-SAMPLE's three answers for F and commit; then run `--phase unblind`
once."

**B5. Step 1 has no label for "S high but SHUFFLE as high", and SHUFFLE is mis-described (SPEC 108, 192-193, 206, 246-249, 297).**
Shuffling positions 1…1023 inside a window keeps the window's bag of words, so topic co-occurrence survives. Unigram
statistics alone are not what is held fixed. When S.lo ≥ θ_low and gain.hi ≤ 0, the case falls into INDETERMINATE.
That is the refutation the §1.3 row 108 promises, and it gets no label. Fix: in §5 and §8, say "SHUFFLE keeps each
window's bag of words and destroys word order". Add to step 1, before `else`: `elif S.lo >= θ_low and gain.hi <= 0:
RECOVERED-WITHOUT-WORD-ORDER`.

**B6. The "fixed sequence 1 → 2 → 3" claim is false as written (SPEC 233, 254, 279; design.md §5).**
Step 3 is read whenever step 1 is RECOVERABLE or NOT-RECOVERABLE. That includes the case where step 2 is DNC because
step 1 was NOT-RECOVERABLE. Steps 2 and 3 are therefore parallel after step 1, and α = 0.05 for each does not control
the family-wise error. The design said a later test is confirmatory only if the earlier one reached a verdict. Fix:
"Step 1 gates steps 2 and 3, which run in parallel at α = 0.025 each (percentile 97.5 % intervals). §7 is restated to
match, and a dated deviation from design.md §5 is added."

**B7. G-RECIPE has no room precondition (SPEC 224, 267-268).**
If PG1's budget-0 cloze is already near PARENT, the paired gain over budget 0 cannot be positive. G-RECIPE then fails
twice and the run STOPS "with the recipe named", which is a wrong conclusion. No first-hand PG1 cloze number exists
(SPEC 119). Fix: "G-RECIPE is read only if S₀,D(VLM-HOP, 0) ≤ 0.70. Above that, G-RECIPE does not count: π0 training
proceeds, and a NOT-RECOVERABLE-AT-16M label carries RECIPE-UNVERIFIED." A RECOVERABLE label needs no recipe control.

**B8. Learning-rate confounds sit inside confirmatory contrasts (SPEC 234, 296).**
AFFINE gets its own learning-rate grid, but LAST3 borrows FULL's rate. A badly matched rate pushes ρ_last3 down and can
turn LAST-LAYERS into BODY. Step 3's Δ compares an arm whose rate was tuned on itself (VLM-HOP) with one that was not
(ROBOT-HOP), which favours ROBOT-HOP-DEEPER. Fix: "Add J4b: LAST3 × {1e-4, 5e-4, 2e-3} on VLM-HOP at 1M, read on D,
pick rule as §6.2. Add J3b: FULL × the same grid on ROBOT-HOP at 1M on D, after G-RECIPE passes; ROBOT-HOP arms use
their own D-best rate." Cost: 6 runs at 1M, about 0.3 GPU-h of training plus 6 D readouts (about 1.7 GPU-h).

**B9. G-IDENTITY (b) is two-sided at about 1.4 points, so a PARENT gain makes step 1 DNC (SPEC 204, 222).**
With 8 % discordant items, the paired half-width on D gives 2·hw ≈ 0.0137. Wikipedia text could raise gemma-2b's cloze
accuracy by that much, and S already uses PARENT at the same rung. The stated claim is "does not damage", which is
one-sided. Fix: "(b) fails if acc_D(PARENT, 16M) − acc_D(PARENT, 0) < −max(2·hw, 0.02). An increase is reported, not
gated."

**B10. Decisions from design.md changed without a dated §0 note (SPEC 18-33 vs design.md §2-§6).**
The task's own rule requires a dated note for each. Changed: rank 64 → 256 (151); LAST3 arm added (156); δ_gain
dropped (90-92); R1 decision summed log-probability → per-token mean (133); R2 decision preferred surface → `' A'`
(136-137); F reads cut from every checkpoint to 26 (179); G-PRE known numbers swapped (217); step-3 gating (254);
residual stream bf16, not fp32 (61); the filter drops windows, not documents (189).
Fix: one dated row each in §0.1, with the reason, or the line of the coordinator's brief that ordered it.

## FIX-BEFORE-S-A

**F1. The softmax support differs by object and is not specified (SPEC 61-62, 147-149).**
The head has 256,000 rows for PARENT and FLOOR, 257,152 for ROBOT-HOP and 257,216 for VLM-HOP. R1, R3 and the training
CE normalise over different sets. Fix: "Every readout's log-softmax runs over rows [0:256000]. Training CE runs over
the object's full head." Or state the opposite, but state one.

**F2. G-PIN cannot pass with the REUSED readouts, and MMLU has no pin (SPEC 131, 195, 215, 322).**
`text_eval.py:711` and `:278` call `load_dataset(MMLU_REPO, "all")` without `revision=`. The manifest records a
"resolved commit", which is not a pin. Fix: write the `cais/mmlu` SHA into §4. Pass it in both readouts, and mark them
"REUSED, revision added". Define the check: a wrapper on `from_pretrained`, `hf_hub_download` and `load_dataset` that
raises when `revision` is None.

**F3. The tokenizer assertion cannot catch the failure that matters (SPEC 62, 215, 289).**
"All ids < 256,000" cannot fail for gemma-2b's tokenizer, whose vocabulary is 256,000. π0 has no tokenizer of its own
(`matrix_repo_facts.json`: every lerobot config field is null). So tokenizer parity never tests whether π0's head rows
follow PaliGemma's order. The repo holds no tokenizer facts. A PG1-vs-gemma-2b parity result exists only in S3
`humboldt/humboldt_probe/corpus_resolution.json` (`humboldt_corpus_probe.py:136-140`, five probe strings), unread.
Fix: add to G-PIN "median row cosine of π0 head rows [0:256000] with PG1 `embed_tokens` rows [0:256000] exceeds the
same statistic with rows offset by one by ≥ 0.5; the same for PG1 against gemma-2b; registered failing input: rows
rolled by one."

**F4. G-DATA trips on the smoke rung and has no pivot (SPEC 64, 189-191, 219, 268).**
8 × 32,736 = 261,888 tokens is 1.048 × 0.25M, outside [0.98, 1.02], so J2 raises. A dropped share above 0.20 stops
the run with no pivot, and P-FLOOR's 6-token filter makes that likelier. Fix: "G-DATA bands apply to 1M, 4M and 16M.
P-DATA: if the dropped share exceeds 0.20, use 13-token sequences once (dated); a second failure → STOPPED (G-DATA)."

**F5. G-PRE (a) reads F, which conflicts with G-SEAL (SPEC 217, 227).**
G-PRE (a) prints accuracy on all 14,042 items, F included. G-SEAL's automated "no F aggregate" check then flags every
label SEAL-BROKEN. Fix: run G-PRE (a) on D only, against the D values recomputed from VLAT's per-item arrays: PARENT
41.65, PG1 27.80, π0 25.24, FLOOR 24.33.

**F6. G-FIT has no ceiling (SPEC 225).**
An off-by-one target shift drives CE toward 0, and the gate cannot catch it. The W17 retain arm banked a final loss of
0.0065 nats on wikitext (`w17/controls.json → stability_retain.train.final_loss`). Fix: "Pass also requires the
last-10 % mean CE ≥ 1.0 nats on every non-FLOOR, non-SHUFFLE arm."

**F7. The sample and result paths do not say where they live (SPEC 311, 372-378; README 26).**
§9.1 sends artifacts to S3 `results/relearn/<run>_a<k>/`. §10 uses `results/<run>/samples/…` with no root. `<run>`
names are never listed, and no step says which job copies S3 `out/` into `studies/relearn/results/`. Fix: list the
`<run>` name of every job (J1a…J5, the 9 S-B jobs, the 12 S-C jobs). Add one sync rule:
"`aws s3 sync s3://…/results/relearn/<run>_a<k>/out/ studies/relearn/results/<run>/` after STATUS, with `sealed/`
excluded until the unblind."

**F8. The capacity pivot conflicts with the launcher (SPEC 272-273, 309).**
`config.py:33` already falls back to g6e.4xlarge (`INSTANCE_TYPES = ["g6e.2xlarge", "g6e.4xlarge"]`), "first with
capacity wins; no waiting" (`pg.py:677-678`). A 4xlarge uses 16 vCPU, so the 32-vCPU quota no longer holds four jobs.
The $3.00424/h price has no repo source. Fix: "Every launch passes `--type g6e.2xlarge`. After 4 failed attempts,
`--type g6e.4xlarge` at most 2 at once. Price source: <file:line>." Also add the 4xlarge premium to the $170 ceiling.

**F9. Some pivots are open-ended or missing (SPEC 215-216, 222, 264-266).**
P-PRE says "fix" the OWN-EMBED shell and relaunch. G-PIN, G-BANK and G-IDENTITY (a) raise with no next step. Fix:
P-PRE gives "a second shell miss → STOPPED (G-PRE-SHELL), with the PCR and wrapper comparisons reported". G-PIN and
G-BANK give "rerun J1a once; second failure → STOPPED". G-IDENTITY (a) gives "code defect: fix, rerun the offline
gate, relaunch".

**F10. The already-done audit skipped prior artifacts on these cells (SPEC 35-46).**
Unread, though they exist in S3: MENDELEEV `results/mdl/S3/1a_rec_r512/af59/out/1a_rec_r512/metrics.json` (PG1
recovery with an option-text cloze K per dose; its dose-0 K bears on B7);
`results/mdl/S3/1b-pi0_beh_1b-pi0_graft/rs1/out/1b-pi0_beh/metrics.json`; OWN-EMBED retention
`results/ownembed_retention_full/out/ownembed_retention.json`; PCR's primary file, listed only second-hand.
Fix: read them and add a §0.2 row for each.

**F11. Wrong line: `mmlu_cloze` ends at `text_eval.py:807`, not 829 (SPEC 33, 131, 322).**
Lines 810-831 are the RE-EXPRESS comment block, so the §0.1-6 "correction" is itself wrong. Fix: cite `:632-807`
throughout.

**F12. The freeze is placed before any code exists (SPEC 11, 329).**
The skill requires, at freeze, the NEW/REUSED record verified against the tree and a dry-run on tiny tensors with samples written.
Here code and dry-run come after the tag. Fix: "The user tags `relearn-freeze-v1.0` after S-A step 1: `pytest` green,
the §9.2 record re-verified, and dry-run samples written. J1a launches only after the tag."

**F13. Predictions are never written (SPEC 356).**
"Restate GRID.md's predictions" restates rules. GRID holds no predicted values. Fix: "Before `--phase unblind`,
JOURNAL.md gets one predicted label, one point value and a probability per confirmatory row (1a-3c), written from the
D ladder and committed."

## NOTE

- **N1** (SPEC 196, 292). moral_scenarios has 895 items that share one hash (`eb5773c1246b`, odd), so all of them sit
  in F, 12.0 % of F. VLAT letter accuracy for PARENT is D 41.65 vs F 40.37. Thresholds tuned on D carry over to an F
  with a different mix. Name this in §4 and in the threats table.
- **N2** (SPEC 250). The step-2 rule "DNC if > 5 % of draws have S ≤ 0" cannot fire after RECOVERABLE (S.lo ≥ 0.30).
  Drop it, or keep it only as a bug check and say it has no room to fire.
- **N3** (SPEC 176-177, 138). Scope. ROBOT-HOP-2 and VLM-HOP-AFFINE at 4M and 16M feed no frozen rule. They cost about
  3.5 GPU-h and bring an untested π0.5 pin (b211f3d4 vs VLAT's 7de66397). Cut both; keep VLM-HOP-AFFINE@1M as the
  AFFINE learning-rate search. R3 duplicates G-FIT; keep it optional.
- **N4** Words. Neither of the two banned words appears in the four files. Replace "damage" (204, 296) with "PARENT's MMLU
  cloze accuracy on D falls"; "deeper/shallower" and ROBOT-HOP-DEEPER/SHALLOWER (99, 255) with "Δ > 0 / Δ < 0 at 4M".
  Drop "bring back", "spread through the body", "the content is gone" (3-4, 90) and "tripwire" (67). "π0 at the floor"
  names a label that allows S up to 0.30 (83, 248); call it "S below θ_low at 16M".
- **N5** (SPEC 114-119, 15). §1.4 leaves out three relearning results from the memo that limit the novelty of
  H-RECOVERABLE: Hu et al. 2406.13356, Lynch et al. 2402.16835, Deeb & Roger 2410.08827. The memo is not yet
  committed (README 23).
- **N6** (SPEC 43). The W17 retain row should carry its implausible 0.0065-nat final loss as a caveat.
- **N7** (CLAIMS C8). "First own-embed cloze numbers for … π0 from a primary artifact" is false: PCR's artifact exists
  (B2). Say "first for PG1; π0 reproduces PCR".
- **N8** (SPEC 223, 233-234). G-FLOOR's ceiling assumes chance = 0.25. Use acc_D(FLOOR, 0) + 2·hw. The learning-rate
  pick and G-RECIPE read the same D items, which biases G-RECIPE upward; pick on `is_grid_subset` (`w16_probes.py:218`)
  and test on the rest of D.
- **N9** Smaller gaps. Figure F2 (381) should draw SHUFFLE's S as the null. "Parked in roster order" (408) should
  name the order: exploratory arms first. FLOOR seeds vary only adapter and order, never the random-decoder draw;
  state it. R3 row counts (1,801,350; 4,358; 732,610) come from an HF API read; assert them in the manifest.
- **N10** Cost (SPEC 393-403). The table reproduces exactly from the author's `calc/cost2.py`. But 0.73 GPU-h of S-A
  (banking 0.4, smoke reads 0.25, 0.08 other) is not among the inputs §12.1 states: 6.71 vs 7.44 h. R1 at 8 min batched
  has no artifact. The ceiling uses the unbatched 63.8 h, so it holds. A structured null (PCR's matched-random-ΔW
  builder, `policy_content_readout.py:79`) is available if specificity is ever claimed.

## Definition of done (check 1)

| item | verdict | SPEC lines |
|---|---|---|
| literature, queries recorded | PASS (memo to be committed; N5) | 114-119, 410-430 |
| decision; opposite predictions; simple decisive experiment; pre-mortem responses | FAIL: missing pivots (B7, F4, F9); P-FLOOR breaks parity (B1) | 76-101, 165, 262-274 |
| measurement, interval, refutation table, thresholds on control data, empty grid | FAIL: room check (B3); softmax support (F1); token-statistics row unlabelled (B5) | 121-143, 102-110, 230-240, GRID |
| positive control, null, shuffle per claim; split/k/FDR | FAIL: no R1 known number (B2); α split (B6) | 199-207, 276-281 |
| no prose baselines; code verified; instrument named; record verified; dry-run with samples | FAIL: line 829 (F11); no dry-run before freeze (F12) | 314-325 |
| own worktree; pinned environment and seeds; infrastructure checklist; reproducibility; ephemeral | FAIL: MMLU unpinned (F2); reproducibility not yet possible (F12) | 306-312 |
| runbook order, predictions, forks, sessions, counts | FAIL: G-SAMPLE order (B4); no predictions (F13); forks (F9) | 327-368 |
| sample path, registry, figures, citation checks | FAIL: path root and `<run>` undefined (F7) | 370-382, 410-427 |
| closeout rules | PASS | 367-368 |

## Citation verification (check 3), at `a59e6be54`

| citation (SPEC line) | verdict | note |
|---|---|---|
| `gpu_selection_2026-11-01.md:165-166` (20) | VERIFIED | 1.861 xlarge; 2.24208 2xlarge |
| `pg.py:141` (21) | VERIFIED | `run_instances`; base dict 114-130 has no market options |
| `text_eval.py:356-367` (24); `erlangen_c6b.py:81-106, 147-151` (26); `relearn.py:114` (32) | VERIFIED | docstring; BOS windows, PG1 via `load_pg1`; rank cap |
| `text_eval.py:829` / `:632-829` (33, 131, 322) | WRONG-LINE | function ends at 807 |
| `text_eval.py:51-53`; `entities.py:49-55` (33); `ownembed_retention.py:29-78` (53, 320) | VERIFIED | |
| `vlat_retention.py:76-84`, `:45-57`, `:35-57` (55, 60, 319) | VERIFIED | PG1 extraction loads without `revision` (75-76) |
| `pi0_port.py:16-28` (57, 320) | VERIFIED | function at 18-29 |
| `w16_probes.py:210-216` (66); `reprice_unblind.py:29-30` (67); `swap_back.py:134-150` (128) | VERIFIED | 895-way collisions |
| `text_eval.py:258-345` (135) | VERIFIED | VLAT used `mmlu_accuracy`; docstring 261-267 says identical |
| `text_eval.py:349-405` (138, 323) | VERIFIED | non-overlapping windows; R3's stride is NEW |
| `relearn.py:92-136, 293-312`, `:208` (150, 159, 318) | VERIFIED | schedule there decays to 0; spec's 0.1× floor is NEW |
| `text_eval.py:548-559` (215, 323) | VERIFIED-CLAIM-WEAK | add_special_tokens=False only; see F3 |
| `vlat_swapback.py:90-133`, `:36-133` (217, 321) | VERIFIED | function ends at 129 |
| `gutenberg_gb1.py:34` (185); `lacuna_shell.py:104` (265); `OPERATIONS.md:37` (272); `diff_harvest.py:30` (324) | VERIFIED | |
| `config.py:39` (309) | VERIFIED | `config.py:33` adds the auto-fallback (F8) |
| S3 `erlangen_c6b2/out/erlangen_c6b.json`; `vlat_retention_{disc,conf}/out/retention.json` | VERIFIED | exist; sizes match local copies |

## Number verification (check 4)

| number (SPEC line) | recomputed | source |
|---|---|---|
| $2.24208/h g6e.2xlarge (20); $3.00424/h g6e.4xlarge (273) | 2.24208; 4xlarge NO REPO SOURCE | gpu_selection:166 |
| VLAT 40.97 / 27.35 / 25.18 / 24.33 (39, 217); source_sha 9cf48e52 / 35e4f464 / 25c379b5, π0.5 7de66397 (27-28) | 5753, 3841, 3536, 3417 of 14,042 → match; shas match | retention.json; vlat/metrics.json |
| ERLANGEN 11.790308 / 22.221810, 64 × 512 (25, 40) | 11.790308, 22.221810; n_windows 64 | erlangen_c6b.json |
| D 6,589 / F 7,453 (65) | 6,589 / 7,453 | VLAT per_item_hash parity |
| 313,786,368 / 52,299,776 / 4,198,400 params (32, 96, 157); S_N 31/123/489 and realized tokens (63-64) | match (17,432,576 per layer); smoke 261,888 = 1.048 × 0.25M | Gemma-1 shapes; arithmetic |
| SAV-A π0, PG1, random (41) | match (24.594 + 100·0.15779·S) | sav/metrics.json, sav/controls.json |
| SHARP-2 0.360 [0.283, 0.435] (42) | 0.3597 [0.2827, 0.4351] | sharpen_metrics.json |
| W17 retain +0.94-1.30 pp (43) | S × 26.15 → 1.30, 1.18, 0.94 | w17/metrics.json cell_S.ret_16k |
| PCR 41.80 / 24.60 / 24.16 (44, 240) | second-hand only (dossier); primary in S3 unread (B2) | cluster4.md:186-194 |
| wikitext rows 1,801,350; 4,358; 732,610 B (22, 186) | NO REPO ARTIFACT (HF API) | — |
| vast headroom $4.49 (408); 0.12 h per launch (395) | 42 − 37.51; 6.3-7.3 min | spend.json realized_usd; gpu_selection:192 |
| tok/s, R1 8/25 min, R3 3 min, AFFINE 0.4×, LAST3 0.5× (393-394) | estimates; R2 6 min from S3 timestamps | audit 5.3, 5.5 |
| 44 / 46 / 26 / 27; 281.9M tokens (395-396) | 11+23+10; 13+23+10; 5+4+17; 6+9+12; 281.86M | roster §3, §9.3-9.5 |
| GPU-h 38.1-43.4 / 58.5-63.8; $85-97 / $131-143; ceiling 74.2 h, $166, $170 (398-406) | match (author's script); see N10 | calc/cost2.py |
