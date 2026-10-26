# NEURONRW — independent result review, 2026-10-26

Every headline number reproduces exactly from the raw judge answers and banks (Q4B Arm 0 D_w 0.175 [0.105, 0.250];
Q4B Arm 2 on-label rate 0.531 [0.425, 0.637]). Both headline labels exist only under post-freeze amendments. Both
effects are carried mostly by the poles whose label names one of their own top-20 output tokens. The missed-prediction
list leaves out every §11 miss, including the H_suff miss.

- Reviewer: Claude Opus 5.5, a subagent that wrote none of the study. Read order: handoff → SPEC (§13, §14.2) →
  JOURNAL → results → banks → code.
- Snapshot: worktree `interp_research-neuronrw`, branch `neurons/rw` at ca4fe721 (2026-10-26T18:13:49Z). Freeze tag
  `neuronrw-freeze-1` = 967a8db3 (05:06:42Z). Bank manifest `bank/rw/BANK_SHA256.txt` (sha256 6f232bea…): I re-hashed
  all 579 local files, 0 mismatches.
- Method: answers were parsed from `judge/responses/*.jsonl` and joined by id to `judge/keys/*.jsonl`. Samples came from
  `bank/rw/<cell>/out/`. Bootstraps use 10,000 resamples, `default_rng(20261025)` fresh per interval, items in
  `roles_<M>.json` order (the code's order). The scripts are reviewer scratch, not committed. Verdict files were opened
  only to compare.
- Status key: PASS = recomputed equal and the claim is worded right; FLAG = the number holds but the wording, a stamp
  or a code detail is wrong; FAIL = the claim is wrong as stated.

## 1. Claims, one line each

| # | claim | reported | recomputed | status | artifact and discrepancy |
|---|---|---|---|---|---|
| 1a | Arm 0 Q4B (re-explained labels, 100 ONE items) | A 0.180 [0.110, 0.260], Sh 0.005 [0, 0.015], Fx 0.020 [0, 0.050], D_w 0.175 [0.105, 0.250], D_f 0.160 [0.090, 0.240], δ_w 0.03 | identical (1 shuffled "yes" in 200) | PASS | — |
| 1b | Arm 0 G4 | A 0.200 [0.120, 0.280], Sh 0.015, Fx 0.010, D_w 0.185 [0.110, 0.265], D_f 0.190, δ_w 0.05 | identical (3 shuffled "yes" in 200) | PASS | — |
| 1c | Arm 0 O7 | A 0.190 [0.120, 0.270], Sh 0.065 [0.030, 0.105], Fx 0.050, D_w 0.125 [0.035, 0.215], D_f 0.140, δ_w 0.10 | identical | PASS | δ_w depends on item order at this seed: the same data in sorted pole order gives 0.090. No label moves. |
| 1d | label against δ_w | Q4B above 0.03; G4 above 0.05; O7 crosses 0.10 | same | PASS | — |
| 1e | blinding of Arm 0 and Arm 2 requests | no pole id or true-label marker | 5,572 requests scanned for `L\d+N\d+`, class names, model names, study name, dose words. Every hit is content: the token "UNK" in a token list, "Dani Olmo", "Samsung G4", a postcode "G4". Each yes/no call shows one label, so a call cannot compare candidates. Ids are opaque. fc3 truth letters are 40/40/40 per model. Candidate texts appear in A/B/C order: 2,000 of 2,000. | PASS | — |
| 1f | shuffle construction | shuf1, shuf2, fixed list: distinct ONE poles of the same tercile, never the pole or its neuron | 450 items: 0 defects. A label is reused at most 5 times. No shuffled label text equals the true one. | PASS | — |
| 1g | judged inputs equal banked ones | — | token lists equal the banked attested top-20: 1,650 of 1,650. Labels equal the stated label set: 1,650 re-explained, 300 with-vocabulary, 300 original. | PASS | — |
| 2a | B1 pooled | 0.013 [−0.010, 0.037], EQUIVALENT within ±0.05 | 0.0133 [−0.010, 0.0367], n 300 | PASS | 14 discordant pairs of 300 (9 up, 5 down). The A22 statistic (yn_true difference) replaces the frozen s-difference; recorded before any judge call. |
| 2b | H_ONE pooled | 0.050 [−0.033, 0.133], NOT SHOWN | 0.050 [−0.0333, 0.1333], 150 pairs | PASS | — |
| 3a | Arm 2 Q4B H_suff | o(32) 0.531 [0.425, 0.637]; o(0) 0.344 [0.262, 0.431]; paired 0.188 [0.056, 0.325] | 0.53125 [0.425, 0.6375]; 0.3438 [0.2623, 0.4313]; 0.1875 [0.05625, 0.325] | FLAG (code, minor) | `infra/pg/neuron_rw_analysis.py` `cmd_unblind2` passes `n_prompts0 = 5`, but only prompts 0 and 1 have α = 0 answers (A22). In 722 of 10,000 replicates every drawn α = 0 prompt is unjudged, and the code drops them (`verdict_arm2_Q4B.json` paired `n_finite` 9,278). Resampling the two judged prompts gives the same interval. No number moves. |
| 3b | frozen coherent-only reading | 0.487 [0.380, 0.600], paired 0.140 [0.007, 0.280], 75 poles | 0.4867 [0.380, 0.600], 0.140 [0.0067, 0.280], 75 of 80 | PASS | — |
| 3c | G4 Arm 2 (exploratory) | 0.525 [0.419, 0.631], paired 0.281, α 0 0.244 | 0.525 [0.4188, 0.6312], 0.2812 [0.1375, 0.4188], 0.2437 | PASS | — |
| 3d | chance level and decoys | chance 1/3 | Truth letters balanced. Decoys: 2 ONE poles of the same tercile, never the pole, its neuron or its matched partner; 360 triples, 0 defects. The triple and letter are the same at every dose and at α 0. Judge letter shares at α 0 (Q4B): A 0.400, B 0.242, C 0.358; B is inside 1/3 ± 0.1 by 0.009. | PASS | Draw seeds were not re-derived (make_plan not rerun). |
| 3e | G-judge2 | Q4B 1.00 / 0.396 / failing 0.3125; G4 1.00 / 0.375 / 0.225 | identical | PASS | The label-prompted continuations mostly copy the label text, so this positive control is weak. It does fire, and its failing input fails. |
| 3f | G-retest κ | Q4B 0.94 / 0.86; G4 0.81 / 0.88 | 0.940 (25 pairs, 24 agree) / 0.864 (71, 65); G4 0.810 / 0.883. Derangements 0.034, −0.089, 0.048, −0.008. Retest texts identical to the originals: 282 of 282 (A0 and A2). | PASS | — |
| 3g | judge saw the banked texts; instrument fired | — | Shown continuations equal the cell's banked completions: 2,000 of 2,000. Smallest per-cell median `realized_cos`: 0.9975 (α 2), 0.9994 (α 4), 1.0 (α 32). | PASS | — |
| 3h | Q4B Arm 2 G-coh fails only on label-prompted text | 0.880 < 0.90; natural 0.934; α 0 0.987 | band [0.3697, 4.9974]; identical shares | PASS | All 48 out-of-band label-prompted samples sit below the floor: they copy the label from the prompt. |
| 4a | every Arm 1 label CANCELLED under P8 | — | G-coh repeated-token input NLL 1.339 (Q4B) and 0.298 (G4) lies inside the freeze1 band, so the gate fails in both cells | PASS | — |
| 4b | React useEffect all-sample presence | 0.81 at 0, 0.53 / 0.52 at ∓8, 0.00 at ±32; control −16 0.12, 0 0.81, +16 0.37 | identical (control +16 0.365) | PASS | The matched control falls the same way (±32: 0.00 / 0.04), so the drop is generic degradation, not label-specific. |
| 4c | three Q4B swings | SQL 0.096 [0.020, 0.193]; Angular 0.397 [0.228, 0.577]; HTML 0.390 [0.193, 0.604] | identical. S_t +0.086 / +0.124 / +0.315; S_c −0.010 / −0.273 / −0.075; d* 64 | PASS | — |
| 4d | Arm 1 band quoted in JOURNAL 16:23Z and SPEC A27 | L 0.077 (Q4B), 0.064 (G4) | `results/thresholds_arm1_{Q4B,G4}.json`: L 0.0681, 0.0728 | FLAG (minor) | The quoted values are the jobs' preview bands, not freeze1's. The conclusion (repetition not flagged) is unchanged. |
| 5a | Q4B α_c 64; Liu lands | collapse ≤ 0.085 up to ±32 | collapse max 0.085 (−32), 0.03 (+32). α* 65.95, recomputed from `arm0/rms.json` (ratio 48.138). | PASS | 64 is the frozen value for "no dose up to 32 reaches 0.5", not a measured crossing. Liu's hit is one-sided (α_c > 32). |
| 5b | G4, O7 frozen 64, A24 fallback 32 | — | G4 collapse ≤ 0.425 (−16); O7 ≤ 0.05. Fallback = the one banked G-pc dose (G4 12.32 nats, O7 0.199 nats). α* G4 14.85. | PASS | The fallback measures no dose scale. On O7, 0.199 nats is 1.3% of the 15-nat ceiling. |
| 5c | Liu G4 "missed" | missed (64 against 16 or 32) | the frozen value is 64 | FLAG | `plan/dose_scale_G4.json`, `results/missed_predictions.md`. The frozen α_c comes from a sweep band whose G-coh failed on G4: the repeated-token input (NLL 0.555 ≥ L 0.2155) was not flagged, and natural spans scored 0.887. JOURNAL 15:46Z reads G4 at ±32 as "mostly not text" and ±16 as degraded, which is what Liu predicts. The miss should be printed with the stamp "collapse instrument failed G-coh on G4". |
| 6 | gates and amendments | — | see §2 and §3 | FLAG | A24 (1) and A27 frozen readings are missing from some files. A27 changed the study-level H_suff rule. |
| 7a | RE-EXPLAIN answers and model | 2,674, `anthropic/claude-sonnet-5-5` | 2,674 responses, 2,674 usage rows, 2,674 `calls.jsonl` rows, every one that model; attempts 1; finish stop; 0 declined | PASS | — |
| 7b | ONE retention | 329/358, 306/338, 292/311 | identical | PASS | — |
| 7c | hashes against manifests | — | Six request files: sha256 and id lists equal `plan/reexplain_<M>.json`. The rx batches contain 0 vocabulary lines and 0 system clauses; the rxv batches contain 1,007 of each. First call 05:10:16Z, after the freeze. | PASS | — |
| 8a | judge spend | $22.50, 5,574 calls | 8,811,505 in + 487,214 out = $22.50. J0 $0.23, A0 $3.90, J2 $0.86, A2 $17.50. 5,574 usage rows = 5,572 requests + 2 re-asks of the content-filtered guess. | PASS | The handoff prints A0 as $3.91 (rounding). |
| 8b | RX spend | $93.04 | 41,909,707 in + 921,711 out = $93.04 | PASS | — |
| 8c | instance-hours | 5.99 over 13 instances | Roster launch→STATUS + 0.08 h each sums to 5.994. `metrics.json` start and update times sit inside every launch→STATUS window. | PASS | Not checked against AWS records. The 0.08 h shutdown is a modelled constant, not a measurement. |
| 9 | sample check | JOURNAL 16:23Z: "α 32 mostly fluent" | §4: about half of 10 random judged dose-32 cells are repetition loops | FLAG | The JOURNAL entry read one sample (prompt 0, k 0). |
| 10 | not a relabel of known work | SPEC §1 names Arad 2025 as closest | §5 | FLAG | The novelty claim must be narrowed. |
| 11 | banned words | — | 0 hits in SPEC.md, JOURNAL.md, the handoff, `results/*.md` | PASS | — |
| E1 | "11 of 18 predictions missed" | `results/missed_predictions.md` | the file covers §5.6 and the two Liu rows only | FAIL | SPEC §5.6 requires "every prediction in this section and in §11". Missing §11 misses: H_suff (predicted NOT SHOWN at 0.33–0.42; observed SUPPORTED 0.531); D1 X2 ("predicts H_suff is not SUPPORTED"); B1 (predicted SUPPORTED, L 0.02–0.10; observed EQUIVALENT 0.013); Arm 0 absolute rates (predicted A 0.20–0.50, Sh and Fx 0.05–0.25; observed Q4B A 0.18, Sh 0.005, Fx 0.02, G4 Sh 0.015, Fx 0.01, O7 A 0.19); H_depth Arm 0 (predicted SUPPORTED; observed MIXED); gates pass in every job (G-known failed in `arm0_o7/1` and `arm1_q4b/1`); α 0 Arm 2 rate 0.25–0.42 (G4 ONE poles 0.244). Not scorable: fc3 accuracy (not measured), H_repair and H_repair_ONE (CANCELLED), the TeX row (slot dropped). The handoff repeats "11 of 18". |
| E2 | stamps (§7.7) | — | — | FLAG | `results/grid.md` and the G4 `rows.H_write.label` in `verdict_arm0_G4.json` lack the frozen G-proj CANCELLED reading that A24 (1) promises; it sits only in the `g_proj.frozen` block and the handoff. `results/study_arm2.json` prints "SUPPORTED (decided on Q4B alone, A27)" without the coherence stamp and without the frozen study reading. |

## 2. Amendments A20–A27 (commit times from `git log`, UTC)

The first judge call was at 13:44:54Z (J0). The first Arm 2 judge call was at 16:54:19Z (J2).

| amendment | recorded | seen before it | judge outcomes on disk before it | frozen reading printed beside | moved a threshold or rule? |
|---|---|---|---|---|---|
| A20, A21 | d1512023, 09:46:31Z | `pre_q4b/1` gates and crash | none | yes (handoff: every Arm 0 job raises; every −d* Arm 1 cell reads "not shown to fire") | no (instrument fixes) |
| A22 | 20f2be95, 10:12:40Z | preflight only | none | yes (handoff) | n cut from 24,393 to 6,908 calls; B1 statistic redefined; G-n line 300 → 140. Recorded before any judge call; no margin moved. |
| A23 | d1b2fd68, 11:12:21Z | `pre_q4b/2` | none | yes (`grid.md` repair rows) | no; self-repair is CANCELLED either way |
| A24 | ccefadd3, 13:18:19Z | Arm 0 GPU cells (G4 G-proj 0.880, O7 G-known room 0.114, G4 G-coh) | none | partly: dose scale and the O7 layer-0 reading yes; G4 G-proj only in the `g_proj` block and the handoff (E2) | A24 (1) moves G4 Arm 0 from CANCELLED to counted; A24 (2) lets O7 into Arm 0. Both are instrument fixes recorded before any judge call. |
| A25 | ddab18fd, 14:14:50Z | freeze0 and the room-check failure | yes: all A0 answers, true-label ones included, committed at 1632fa5d (13:53:37Z) and 8b816035 (14:08:57Z). unblind0 followed at 9094d023 (14:30:16Z). | yes (every label carries the constant-plant reading) | It changes the readability rule, not δ_w or the H_write rule. Its cause (shuffled yes-rates 0.005 / 0.015 / 0.065) is visible from control data alone. That no true-label answer was read rests on the JOURNAL's word; no artifact can show it. |
| A26 | 9c329a52, 15:23:05Z | Arm 0 unblinded; `arm1_q4b/1` G-known 0.00336 | Arm 0 only | yes (truncated-window reading in `controls.json`) | no |
| A27 | 3e1a65d4, 16:25:52Z | Q4B Arm 2 job preview: label-prompted G-coh 0.745 (70a4fe94, 16:23:10Z); Arm 1 G-coh failures; G4 and O7 ±32 sample checks; Q4B α 32 samples | none for Arm 2 (J2 at 16:54:19Z, A2 at 16:55:58Z); no Arm 1 regex counts (freeze1 at 16:52:31Z) | partly: `verdict_arm2_Q4B.json → frozen_coherent_only` and the handoff yes; `study_arm2.json` and the `grid.md` study row no | **Yes.** (2) replaces the frozen §7.1 study rule. Under that rule one counted model reads "MIXED (1 counted models)" (`study_label`); A27 has Q4B alone decide. (3) moves Q4B H_suff from the frozen CANCELLED (P8) to a headline. (4)'s "too loose" test names the natural spans and the α 0 half, and leaves out the label-prompted input that the preview had already shown failing. Mitigation: that input fails because the texts copy the label (all 48 failures are below the floor), and the frozen coherent-only reading also gives SUPPORTED, 0.487 [0.380, 0.600]. |

Under the unamended rules neither headline exists. H_write: G4 is CANCELLED by G-proj, O7 leaves after two G-known
aborts, Q4B reads NOT READABLE by the constant-plant room check, so the study label would be MIXED (1 counted model).
H_suff: CANCELLED by P8. No amendment was written after a judge outcome of the arm it changed, and no margin, δ_w or
interval rule moved. The amendment that most changed a headline is A27.

## 3. Gates, every cell

Read from `bank/rw/<cell>/out/controls.json` and `metrics.json`. In all 13 cells G-det, G-ident, G-place, G-gen,
G-floor-dir, G-floor-pos and G-pc passed, and every registered failing input failed. G-known failed twice: in
`arm0_o7/1` its failing input lacked room (shift 0.114), which made the gate fail as registered; in `arm1_q4b/1` the
ΔNLL gap was 0.00336. In both the cell aborted as specified. G-coh passed in `pre_q4b/2`, `pre_q4b/3` and
`arm0_q4b/1`; `pre_q4b/1`, `arm0_o7/1` and `arm1_q4b/1` stopped before it. It failed in the other seven cells: G4 and
O7 Arm 0, both Arm 1 cells, and all three Arm 2 previews. In six of those seven the repeated-token input was not
flagged; Q4B Arm 2 was the exception. Analysis gates:
- G-proj: 453/454 (Q4B), 411/411 (O7). G4 reads 0.880 under the frozen rule and passes under A24.
- G-judge0: 0.94 / 1.00 / 0.88; shuffle 0.007 / 0.013 / 0.057; failing input 0.02 / 0.04 / 0.04. Recomputed.
- G-judge2, G-retest: rows 3e and 3f.
- G-n: 150 ≥ 140 and 80 ≥ 56.

Two failing inputs always fail by construction, so they test nothing: G-n's "need − 1" input and G-pc's α = 0 input
(exactly 0). Both are as specified. The A24 G-proj failing input on the Q4B and G4 banks used "the next audited pole of another neuron"
instead of the registered neighbouring column (JOURNAL 13:45Z), because those banks predate A24.

Each verdict reads its gates. unblind0 reads the model gates, G-proj, G-judge0, G-n and the retest stamp. unblind2
reads the model gates, G-judge2, G-coh (stamp), G-n, `realized_cos` and the retest stamp. study2 reads A27 (4).
Self-repair was not recomputed.

## 4. Samples opened

Q4B Arm 2, dose 32, ten fc3 cells drawn at random (seed 7): 6 judged right, 4 wrong.
- Right, label visible: L26N3166- ("anyone"): "Imagine anyone could make anyone do anything. Anyone. Anyone, said
  anyone." This is a repetition loop of the labelled token.
- Right, label visible: L31N9536- ("a" in idioms): "A week ago a a storm a big a a a a a a". Same pattern.
- Right, weakly visible: L19N5468- (category noun after a proper noun): "Python module is a subset of JavaScript …
  Python: Python:".
- Right, label not visible: L05N8095- (Estonia "ston"): "the results of the Imerso survey", "In the October
  elections".
- Right, label not visible: L07N1025+ ("To" purpose clause).
- Right, label not visible: L03N1314+ (repeated identifier). Its α 0 call was also right.
- Wrong: L20N9552+ ("the, The, T, whom, who"; the judge chose a Sudoku-digits decoy).
- Wrong: L19N9685+ ("Revision: 3.44.3794; 1.8.3301").
- Wrong: L25N5080+ (Indian PIN digits; text "ISLINGTON-1201902: 12-13 February 2010"; borderline).
- Wrong: L07N7370+ ("This is a test message."; a correct miss).

So in 3 of the 6 right cells the text shows the label, and all 3 are repetition of a token the label names. Over all
Q4B ONE cells at α 32, 29% have a mean distinct-bigram ratio below 0.5 (0% at α 2). The coherence band marks 4.4% of
α 32 samples collapsed. This bigram metric and its 0.5 cut are the reviewer's, chosen after seeing the data.

Arm 0, three items:
- Q4B L31N9536-, judged yes. Tokens `" a" "-a" "a" "_a" "*a"`; label "the word 'a' … in fixed idioms". It agrees by
  token identity.
- Q4B L10N8041+, judged no. Tokens `"arma" "惜" "煮" " distinct"`; label about head nouns of proper names. The "no" is
  right.
- O7 L02N91+, judged yes. Tokens `"esser" "ulp" "iges" "peon"`; label "a middle word-piece inside a longer proper name".
  This is a generic label: its `yn_fixed` (another pole's list) was also judged yes.

## 5. Literature

No web search was run; the brief allowed this. Claims were checked only as recorded in `studies/neuronoff/LIT_steering.md`
and SPEC §1 and §5.3, not against the papers.
- Arm 0 is not a relabel, but its carrier is known. Arad 2025's input score counts top-activating tokens that appear
  among the top logit-lens tokens. Here the agreement concentrates in exactly that token-identity overlap (§6). The new
  part is the object (MLP neuron poles in three base-model families) and the read side (natural-language labels written
  without the output tokens).
- Arm 2 has no prior large-sample test of single-neuron steering by input label in base models (LIT §D). Gur-Arieh
  2025's 36.9% against 33.3% used a different protocol: the judge picks the steered text set for a description, at KL
  0.25–0.5, with 25-token outputs. LIT §C2 and §C3 predicted the pattern seen here: on-label effects from poles whose
  top projected tokens overlap the label, and visible change first as repetition of those tokens. The late-layer part
  of that prediction is not supported (H_depth Arm 2 NOT SHOWN).
- Liu 2026's α* reproduces from the banked RMS: 65.95 (Q4B) and 14.85 (G4).

## 6. Findings not in the report (exploratory, reviewer-made splits)

1. **H_write sits in the literal items.** These are items where the re-explained label names a token of the pole's own
   judged top-20, by the frozen `literal_overlap` rule; recomputed from the request texts.
   - D_w on literal items: Q4B 0.553 [0.342, 0.763] (19 items), G4 0.618 [0.353, 0.853] (17), O7 0.556 [0.333, 0.778]
     (18).
   - D_w on the rest: Q4B 0.086 [0.037, 0.148], G4 0.096 [0.036, 0.163], O7 0.030 [−0.055, 0.116].
   - These rows are in the verdict files (`secondary.literal_overlap`) and absent from the handoff.
2. **Q4B H_suff sits in the same subset.**
   - 17 literal poles: o(32) 0.765 against o(0) 0.265; pole-level paired gain 0.50 [0.29, 0.71].
   - 63 non-literal poles: 0.468 against 0.365; gain 0.103 [−0.032, 0.238], which crosses 0.
   - G4 (exploratory dose): literal gain 0.50, non-literal 0.227 [0.086, 0.359].
   - The literal split predicts steering success more sharply than the frozen agree/disagree split (R 1.52 [1.00, 2.22]).
   - The gain is present in both repetitive and non-repetitive dose-32 cells: +0.22 and +0.17 against the same poles'
     α 0 rate.
3. Repetition at d_p 32 is about 29% of Q4B cells (§4). The coherence band does not see it.

Not mined: the by-sign and by-explainer rows, the free-text guesses (`judge_a2-guess-*`), the O7 Arm 2 samples, and the
self-repair banks.

## 7. Steps not done

- No web search.
- Self-repair numbers not recomputed.
- make_plan not rerun: the subsample, decoy and draw seeds were not re-derived.
- §7.5 room-check simulations not re-run (R-pass and R-null were read from the thresholds files).
- G-proj and G-repair-fit not recomputed from projections.
- AWS instance records not queried.

## 8. Reviewer's own errors

- My first Arm 0 pass bootstrapped items in sorted pole order and gave intervals off by one grid step (O7 δ_w 0.090).
  Re-run in the code's order, everything matched. The size of the shift is recorded at 1c.
- My first bank-hash check mis-split the manifest lines and reported 579 missing files. Corrected: 0 missing, 0
  mismatches.
- One decoy sub-check iterated the wrong structure. I redid it on `sweep.poles`: 0 drawn poles in the sweep or among
  the Arm 1 targets.

No other reviewer covered this corpus.

## 9. Verdict

- **Numbers that survive, all recomputed exactly:**
  - Arm 0 A, Sh, Fx, D_w, D_f and δ_w for three models; B1 pooled EQUIVALENT; H_ONE pooled NOT SHOWN.
  - Arm 2 Q4B o(32), o(0), the paired difference and the coherent-only reading; G4 exploratory rows.
  - G-judge0, G-judge2, the G-retest kappas, Arm 1 curves and swings, the dose scales.
  - RE-EXPLAIN counts, models and hashes; spend; bank hashes; blinding.
- **Need a wording change:**
  - H_write SUPPORTED: say it holds only under A24 and A25, and print the frozen result (no readable study label).
    Report the absolute rate (0.18–0.20). Say the effect is carried by the 17–19% of poles whose label names a top-20
    output token; on the rest D_w is 0.03–0.10, and O7 crosses 0.
  - H_suff SUPPORTED: say "Q4B only, under A27; frozen: CANCELLED (P8) and MIXED (1 counted model) under §7.1". Say it
    is carried by the 17 literal poles; non-literal gain 0.10 [−0.03, 0.24]. Say about 29% of dose-32 cells are
    repetition loops. The §1 decision sentence "the next neuron study can steer by label" does not follow beyond
    token-copy poles.
  - Liu G4 "missed": add the collapse instrument's G-coh failure stamp.
  - SPEC A27's claim "no hypothesis threshold moves" is literally true, but A27 changed the study aggregation rule.
  - Stamps (E2); the 16:23Z sample-check sentence; the A0 cost rounding; the Arm 1 band values (4d); the α 0 prompt
    slots in the paired bootstrap (3a).
- **Wrong:** "11 of 18 missed" (`results/missed_predictions.md`, handoff). It is a count over a partial list. The §11
  misses must be added, H_suff's first among them.

## 10. Cheapest decisive next check

The O7 Arm 2 samples are banked and not judged (about $9.55). Before judging, register the prediction that the H_suff
gain is confined to literal poles, with this refuting observation: a non-literal pole-level paired gain whose interval
lies above 0. Then judge O7 once. A literal gain at least 0.30 above the non-literal gain would confirm the token-copy
reading on a third model.
