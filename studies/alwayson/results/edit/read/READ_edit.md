# ALWAYSON SPEC2: the different-model read, 2026-11-03 (Opus 5.5, read-only on the bank and on every existing file)

**Answer first.** Every banked count and every interval in Results 7 to 12 and in the review's table reproduces from `generations/*.jsonl` with a third, independent implementation. The flags agree on 1,000 of 1,000 answers. Under seed 2, ρ^rep = 0.295 [0.000, 0.521] and R_2^rep − R_3^rep = 0.040 [−0.050, 0.125]. Two count errors and four wording errors change no number that decides anything. Three findings change claims:

1. **"Prevents and delays" is not identified.** Result 12 and review F5 say the editor's edit delays the repetition. The cited evidence is a later median onset among the answers that still repeat, and a pure per-token reduction of the repetition hazard predicts that too.
2. **"Nearer the random set" holds only at 4,096 tokens.** On the first 2,048 to 3,072 tokens the always-on arm sits at the editor's-columns arm and above the random arm. Review F5 says "a longer cap would raise every R^rep". Within the bank, R_2^rep falls from 0.140 at 2,560 tokens to 0.090 at 4,096.
3. **The matched Frobenius norm does not match the realized perturbation.** At equal ‖ΔW‖_F, the always-on edit changes the sampled tokens earlier than the random edit on 130 problems, and later on 30 (40 ties).

Artifacts: `recount_reader.py` → `recount_reader.json` (task 1) and `explore_reader.py` → `explore_reader.json` (task 6), both in this directory. Bank: `studies/alwayson/results/edit/1/`.

Counts: (a) 6 items change a claim, (b) 9 items change a number or a wording, (c) 7 process defects.

## 1. Samples (opened before any number below was compared)

- **Prompt.** All 40 rows of `samples/pilot.jsonl` equal `"<|im_start|>user\n" + problem + " Please reason step by step, and put your final answer within \boxed{}." + "<|im_end|>\n<|im_start|>assistant\n<think>\n"` exactly: the spec §2 prompt with the leading space before "Please" and the thinking block opened.
- **Chat template.** `metrics.json → chat_template` records the tail with thinking on (`...assistant\n<think>\n`) and with it off (`...<think>\n\n</think>\n\n`), `on_differs_from_off` true and the template sha256.
- **Generation settings.** `generation.effective` holds temperature 0.6, top_p 0.95, top_k 20, repetition_penalty 1.0, no_repeat_ngram_size 0 and max_new_tokens 4096. The model's own generation config has every sampling field null. Stop ids are 248044 and 248046.
- **One problem through all five arms (problem 17, `test/algebra/988.json`, gold 11).** All five answers open with the identical text "Here's my thought process for solving the equation $\frac{2}{3} = \frac{4}{x-5}$: 1. **Analyze the Request:** …". The arms share the batch seed.
  - A0 ends at the cap inside thinking: "…*Wait, I need to check the previous calculation $2(x-5) = 12$ vs $2(x-5) = 3(4)$.** … Wait, $3(4) = 12$. … Cross".
  - A1 ends at the cap: "…Wait, looking at the prompt again: "put your final answer within \boxed".
  - A2 ends at the cap: "…If I multiply by 3, I get $2 = \frac{12}{x-5}$. Wait…".
  - A3 closed thinking at 3,763 tokens and ends "**Final Answer:**\n\boxed{11}". It is exact and not flagged rep.
  - A4 ends at the cap: "…Is there any interpretation where".
  - None of the five is flagged rep. Four are cut.
- **The 8 A1 answers that closed `</think>`.**
  - Seven answers (problems 40, 113, 124, 140, 141, 186, 195; 944 to 3,595 tokens; eos) end in a final `\boxed{…}`: 4, 65, 84, 4, `11\sqrt{2}`, 17 and `5r^5`.
  - Six of the seven are exact under the string rule. Problem 141 boxes `11\sqrt{2}` against gold `11\sqrt2`, which a symbolic grader would accept.
  - Problem 34 (`test/counting_and_probability/1009.json`) closed thinking, then ran to 4,096 tokens without a box ("…Let's assume the question is asking"). It counts as cut and capped, but not capped inside the thinking block.
- **One answer flagged rep (A0, problem 0).** The banked `rep_ngram` occurs at token positions 287, 333, 354 and 375. The triple 333, 354, 375 has stride 21 and a span of 52 tokens. The text ends "…So $108000 = 2^5 \cdot 3^3 \cdot 5^3$.\nWait, $108000 = 108 \times 1000$.\n$108 = 2^2 \cdot 3^3$.\n…Wait, $108 = 2^2 \cdot". Those are short lines repeated with small variations.
- **One answer not flagged rep (A0, problem 1, capped).** It ends in "Wait, let's re-calculate $h_c$" lines whose period is longer than the rule's 45-token stride limit. The rule misses that loop.
- **Record checks over all 1,000 answers** (`recount_reader.json → checks`):
  - `len(ids) == n_new` on 200 of 200 per arm.
  - `eos` holds exactly when n_new < 4,096, on 200 of 200.
  - Every seed equals 1000 + 50 × batch, and every batch equals index // 50.
  - unique_id, answer and row equal `problems.json` on 200 of 200.
  - No text is empty.
  - Every banked `rep_ngram` equals the ids at my onset (the smallest qualifying start), and recurs at stride d with 10 ≤ d ≤ 45 (0 failures in every arm).
  - Capped answers whose `\boxed{` occurs only inside the unclosed thinking block: 31, 24, 24, 26, 26. They count as cut, as the spec says.
  - The ids were not decoded (no tokenizer was loaded). The text-side flags (`think_closed`, `boxed`, `cut`) were recomputed from the banked text and agree on 1,000 of 1,000.

## 2. Recount (task 1): `recount_reader.json`, seed 2, 2,000 draws, paired

My rule is the spec's statement: a 10-gram at p, p+d and p+2d, non-overlapping (d ≥ 10), all inside 100 tokens (d ≤ 45). It is implemented with a map from each 10-gram to its positions, which differs from the job's cumulative-sum scan and from the coordinator's brute force.

| quantity | write-up (RESULTS / REVIEW / JSON) | reader, seed 2 | agree? |
|---|---|---|---|
| rep count A0..A4 | 134, 73, 116, 124, 104 | 134, 73, 116, 124, 104 | yes (flags 1,000 of 1,000) |
| cut count | 198, 193, 198, 198, 200 | same | yes |
| L_0..L_4 | 0.990, 0.965, 0.990, 0.990, 1.000 | same | yes |
| L intervals | [0.975, 1], [0.940, 0.990], [0.975, 1] ×2, [1, 1] | same | yes |
| R_1; R_2; R_3; R_4 (loop) | 0.025 [0.000, 0.050]; 0.000 [−0.015, 0.015]; 0.000 [−0.020, 0.020]; −0.010 [−0.025, 0.000] | same | yes |
| boxed; think closed; exact | 2, 7, 2, 2, 0; 2, 8, 2, 2, 0; 2, 6, 2, 2, 0 | same (exact read from the bank) | yes |
| mean new tokens | 4,086, 4,036, 4,072, 4,081, 4,096 | 4,086.2, 4,036.4, 4,071.7, 4,081.4, 4,096.0 | yes |
| capped inside the thinking block (Result 8) | "198, 193, 198, 198 and 200" | **198, 192, 198, 198, 200** (A1: 193 capped, one after `</think>`, problem 34) | **no, A1 off by one** |
| rep_0..rep_4 | 0.670, 0.365, 0.580, 0.620, 0.520 | same | yes |
| R_1^rep | 0.305 [0.220, 0.385] (s0) / [0.220, 0.395] (s1) | 0.305 [0.215, 0.385] | yes (seed) |
| R_2^rep | 0.090 [0.000, 0.175] / [0.005, 0.175] | 0.090 [0.000, 0.170] | yes |
| R_3^rep | 0.050 [−0.035, 0.135] / [−0.035, 0.140] | 0.050 [−0.040, 0.135] | yes |
| R_4^rep | 0.150 [0.060, 0.240] / [0.060, 0.245] | 0.150 [0.065, 0.235] | yes |
| ρ^rep | 0.295 [0.000, 0.532] / [0.018, 0.533]; 0 dropped | 0.295 [0.000, 0.521]; 0 dropped | yes; contains 0.5 under all three seeds |
| R_2^rep − R_3^rep | 0.040 [−0.050, 0.130] / [−0.050, 0.125] | 0.040 [−0.050, 0.125] | yes; contains 0.05 |
| R_2^rep − R_4^rep | −0.060 [−0.145, 0.030] | −0.060 [−0.150, 0.025] | yes |
| R_4^rep / R_1^rep | 0.49 [0.22, 0.75] | 0.492 [0.233, 0.750] | yes |
| paired vs A0 (freed / added) | 77/16, 48/30, 44/34, 59/29 | same | yes |
| onset median among flagged | 1,817, 2,158, 1,969, 1,655, 1,663 | 1,816.5, 2,158, 1,969, 1,655, 1,663 | yes |
| onset < 2,048, share of 200 | 0.41, 0.18, 0.305, 0.395, 0.285 | same (onset = start of the first repeated 10-gram) | yes (see b6 for the wording) |
| A1 answers boxed after closing thinking; exact (REVIEW header) | "five … (four of them exact)" | **7; 6 exact** (`metrics.json → counts.A1`: boxed 7, exact 6) | **no** |
| realized vs intended ‖ΔW‖_F | "within 1e-4" | largest gap 6.2e-5 (A4 block 19) | yes |
| A4 norm share | 0.23 and 0.35 | 0.4031/1.7489 = 0.230; 0.4942/1.3988 = 0.353 | yes |

## 3. Gates (task 2): `verdict_edit.json → gates`; code `scripts/verdict_edit.py`

| gate | could it fail on this bank? | sided | read by the rules? | does the failing input fail for the stated reason? |
|---|---|---|---|---|
| known_number | yes (a wrong rebuild changes the hash; the job also asserts it) | equality | yes (`core_failed`) | yes: the swapped columns hash elsewhere (`441c89…`, `f18971…`) |
| restore | yes | equality, bitwise and by hash | yes | yes, by hash: the A2 hashes replace the readback. The banked `equal_bitwise` true is kept, so only the hash half is exercised |
| identity_forward | yes | one-sided ≤ 1e-3, which is right for a distance | yes | yes: A1 gives 4.03 over the whole prompt and 1.81 at the last position. It covers the 54-token prompt forward without cache, not the cached decoding path. The bitwise restore covers the weights |
| positive_control | **failed** (0.025) | floor only | yes | data-independent (R = 0 by construction). **On this bank the gate fails without the failing input, so the `positive_base` exit 1 shows nothing here** (c2) |
| room | yes | **floor only, no ceiling**: saturation at 0.99 passed (review F1) | yes | data-independent constant 0.0 |
| detector | yes | floor only (≥ 1 of 8 pilot answers fires) | yes | yes for the shuffle. **It cannot catch an over-firing rule**: the 5-gram rule fires on 0.965 of A0 answers and passes all three conditions (8 of 8 pilot A0 fire, the planted sequence fires, the shuffled copy does not) (c3) |
| completeness | yes | equality | per rule | yes (199 answers) |
| samples | yes | equality | yes | the failing input is internal (the last row dropped) and is not one of the seven registered |

Amendment 2b's gates (`exploratory_rep_fable.json → gates`): the "failing inputs" are hard-coded booleans (`not (0.0 >= PC_FLOOR)`) that never pass through the gate computation. Result 9's "the two failing inputs fail" is true by construction (c1).

## 4. Sources outside the bank, and the ops record (task 4)

- **The editor's eval cap of 32,768 tokens and presence penalty of 1.5.** `sources/exp8_math_README.md` line 41 states both. Verified.
- **Weight-space share** (`offline_fable.json`). S_on carries 0.0134 (block 15) and 0.0200 (block 19) of Σ(u·W)². Random 64-sets have mean 0.0178 and 0.0191, 95th percentiles 0.0331 and 0.0385. The editor's set carries 0.252 and 0.160. These are RESULTS' 1.3 and 2.0 percent and the review's 3.3 and 3.8. Verified.
- **Strengths and norms** (`metrics.json → arms`). A3 has 6.613 and 5.064. A4 has 1.383 and 2.120. A2's norms are 0.4031 and 0.4942. A1's are 1.7489 and 1.3988. Verified.
- **Numbers without an artifact:**
  - The $3.3 cost: the $2.24 per hour price is prose in the ops record only.
  - The "about 4.4 GPU-h" re-run estimate in the Decision: no calculation is banked. 600 × 5 answers at the banked 873 s per 200 answers gives 3.64 h of generation before pilot and setup.
  - The launch time 08:49:44Z and STATUS time 10:17:30Z come from `pg`, not from the bank. They are consistent with it: the job started 08:52:27Z and finished 10:17:08Z.
- **Ops record** `infra/aws_pg/operations/2026-11-03_alwayson_edit_run.md` against `metrics.json`:
  - started and finished: agree.
  - wall 5,156 s: agrees with `timing_s.wall_total` 5,156.5. It exceeds finished − started (5,081 s) because the clock starts in `main()` before the pip install, the download and the load.
  - pilot 227 to 235 tokens/s: agrees.
  - 873 to 875 s per arm: agrees (872.6 to 875.2).
  - **"879 to 963 tokens/s": the batches give 867.6 (A1 batch 3) to 966.1 (A4 batch 1).**
  - **"213 to 231 s per batch": the batches give 212.0 to 231.3.**
  - **"peak memory under 48 GB": `memory_max_allocated_gb` is 7.89. 47.67 GB is the GPU's total.**

## 5. Figure (task 5): `figures/fig1_edit.png` against the JSONs

- **Left panel.** Bars 0.990, 0.965, 0.990, 0.990 and 1.000 and their intervals match `verdict_edit.json → reported.arms`. The positive-control line at L_0 − 0.15 = 0.84, the room line at 0.50 and the title's R_1 0.025 [0.000, 0.050] match.
- **Middle panel.**
  - The bars (0.670, 0.365, 0.580, 0.620, 0.520) match.
  - The intervals are rep_0 minus the seed-0 paired R interval: A1 [0.285, 0.450], A2 [0.495, 0.670], A3 [0.535, 0.705], A4 [0.430, 0.610]. A0 has none.
  - The arms' own percentile intervals (seed 2, `recount_reader.json → rep.share_interval_own`) are A0 [0.605, 0.735], A1 [0.300, 0.430], A2 [0.515, 0.650], A3 [0.550, 0.685], A4 [0.455, 0.590].
  - **Assessment: misleading as drawn, acceptable if labelled.** On an axis labelled "share of the 200 answers", the bars read as per-arm intervals. A0 appears to be known exactly. The derivation is stated only in a code comment, not in the figure. Comparing an arm's interval with the A0 bar top does read the paired test correctly, and that is the only comparison the panel supports.
- **Right panel.**
  - The points (0.305, 0.090, 0.050, 0.150), the seed-0 intervals and the text box match `exploratory_rep_fable.json`.
  - The E1 line is drawn at 0.5 × R_1 = 0.153 and the E2 line at R_3 + 0.05 = 0.100. Both lines are point estimates. Reading R_2's interval against them ignores the uncertainty in R_1 and R_3. The text box carries the correct intervals.
  - The title "removes 0.30 of the editor's reduction" should say "achieves 0.30 of the editor's reduction".
- **Legibility.** The x-tick labels overlap and cannot be read in all three panels. "room floor 0.50" overprints the A4 label "0.520" in the middle panel.

## 6. Exploratory checks (task 6; every number EXPLORATORY): `explore_reader.json`

- **Rule sensitivity (`rules`).** Each row gives ρ^rep and E2 = R_2 − R_3 with seed-2 intervals.

  | rule | rep_0 | R_1^rep | ρ^rep | E2 |
  |---|---|---|---|---|
  | frozen | 0.670 | 0.305 | 0.295 [0.000, 0.521] | 0.040 [−0.050, 0.125] |
  | stricter, 20-gram | 0.360 | 0.305 | 0.311 [0.018, 0.522] | 0.030 [−0.055, 0.115] |
  | stricter, five repeats | 0.200 | 0.160 | 0.375 [−0.036, 0.675] | −0.005 [−0.060, 0.050] |
  | looser, 5-gram | 0.965 (saturated) | 0.015 | positive control fails | — |
  | looser, overlap allowed | 0.675 | 0.300 | 0.300 [0.000, 0.535] | 0.040 [−0.050, 0.130] |
  | looser, 200-token window | 0.805 | 0.330 | **0.288 [0.050, 0.495], below 0.5** | 0.050 [−0.025, 0.125] |

  The E1^rep reading sits on its line. Its upper end is 0.495 to 0.535 across four rules and three seeds (0.675 under five repeats), and one looser rule flips "not separated" to "H_const refuted".
- **First 2,048 tokens and the cap trajectory (`truncation`).** Repetition completed within t tokens:

  | t | R_1^rep | R_2^rep | R_3^rep | R_4^rep | ρ^rep | E2 |
  |---|---|---|---|---|---|---|
  | 1,536 | 0.115 | 0.035 | 0.000 | 0.020 | 0.304 [−0.572, 0.846] | 0.035 [−0.035, 0.105] |
  | 2,048 | 0.225 | 0.105 | 0.010 | 0.120 | 0.467 [0.128, 0.757] | 0.095 [0.015, 0.175] |
  | 2,560 | 0.300 | 0.140 | 0.055 | 0.155 | 0.467 [0.186, 0.692] | 0.085 [0.000, 0.170] |
  | 3,072 | 0.300 | 0.115 | 0.050 | 0.135 | 0.383 [0.109, 0.614] | 0.065 [−0.020, 0.150] |
  | 4,096 | 0.305 | 0.090 | 0.050 | 0.150 | 0.295 [0.000, 0.521] | 0.040 [−0.050, 0.125] |

  Shares at 2,048 tokens are 0.395, 0.170, 0.290, 0.385 and 0.275.
- **Split halves (`split`).**
  - ρ^rep is 0.333 on even and 0.265 on odd problem indices. E2 is 0.070 and 0.010.
  - Per batch of 50, ρ^rep is 0.333, 0.000, 0.643 and 0.250. E2 is 0.10, 0.10, 0.04 and −0.08.
  - R_1^rep is stable per batch (0.30, 0.32, 0.28, 0.32).
- **Batch seed (`batch`).** Between-batch variance against random 4 × 50 partitions gives no batch effect:

  | quantity | permutation p |
  |---|---|
  | rep_0 | 0.78 |
  | per-problem R_1 | 0.99 |
  | per-problem R_2 | 0.58 |
  | per-problem R_3 | 0.12 |
  | per-problem R_2 − R_3 | 0.45 |

  With one seed per batch, batch and seed are confounded with the batch's 50 problems. Neither explains variance here.
- **Shared prefix (`divergence`).**
  - Every arm uses the same seed per batch as A0, so answers share a prefix. They diverge early. The median first differing token is 39.5 (A1), 69.5 (A2), 135 (A3) and 103 (A4).
  - No answer is identical to A0's. At most 4 A0 repetitions complete before divergence.
  - So the pairing barely couples the flags, and the paired bootstrap is in effect unpaired.
  - Pilot against full run for the same arm and problem: the first differing token is 1 to 50 (batch 8 against batch 50). This confirms that a sample depends on its batch.
  - **At equal ‖ΔW‖_F, A2 diverges from A0 before A3 on 130 problems and after on 30 (40 ties). It diverges before A4 on 95 and after on 40 (65 ties).**
- **Answers that A1 frees from repetition (`freed`).**
  - Their A0 completion has median 2,032 against 1,712 for the answers that keep repeating (permutation p = 0.10). The random arm shows 1,914 against 1,857 (p = 0.76).
  - By subject: A1 frees algebra 22 of 31 and prealgebra 19 of 27, but number theory 6 of 19 and geometry 4 of 13 (permutation p = 0.032). A4, the same columns, shows the same pattern (p = 0.020). A2 gives p = 0.55 and A3 p = 0.15.
  - Four arms were tested, so p ≈ 0.02 to 0.03 is a hint, not a finding.
- **Delay (`delay`, `truncation_proportional_hazard_reference`).**
  - Among problems that repeat in both A0 and the arm and diverged before A0's completion, A1 completes later in 35 and earlier in 22 (median +310 tokens). A3 completes later in 34 and earlier in 52 (median −275).
  - The observed ratio rep_1(t)/rep_0(t) at t = 512, 1,024, …, 4,096 is 0.67, 0.58, 0.55, 0.43, 0.42, 0.47, 0.54, 0.545. A constant hazard ratio k = 0.41, fitted at 4,096 tokens, predicts 0.42, 0.43, 0.45, 0.47, 0.50, 0.51, 0.53, 0.545.
  - The early ratios are above that reference, not below it as a delay would predict, and they rest on small counts.

## 7. The three lists

### (a) Items that change a claim in RESULTS or the review

- **a1.** RESULTS Result 12 ("the editor's edit both prevents and delays the repetition") and review F5 ("delays the repetition as well as preventing it").
  - The evidence cited is the median onset among flagged answers (1,817 → 2,158). A pure reduction of the per-token hazard predicts that shift, because fewer answers enter repetition early.
  - Two tests don't separate a delay from that reduction:
    - The ratio rep_1(t)/rep_0(t) runs 0.67, 0.58, 0.55, 0.43, 0.42, 0.47, 0.54, 0.545 against a constant-hazard-ratio reference of 0.42 … 0.545.
    - The paired completion shift (+310 tokens on 35 against 22 problems) is predicted by a lower hazard as well.
  - Suggested claim: "the editor's edit lowers the share that repeats at every cap from 1,024 tokens on; a delay is not separated from a lower rate".
  - Artifact: `explore_reader.json → truncation, truncation_proportional_hazard_reference, delay`.
- **a2.** Review F3 and Disposition ("by the points it sits between them, nearer the random set") and the RESULTS Decision ("between the random set and the editor's own columns").
  - This holds only at the 4,096-token cap: R_2^rep 0.090, R_3^rep 0.050, R_4^rep 0.150.
  - With repetition counted within 2,048, 2,560 and 3,072 tokens, R_2^rep is 0.105, 0.140 and 0.115. That is at R_4^rep (0.120, 0.155, 0.135) and above R_3^rep (0.010, 0.055, 0.050).
  - At 2,048 tokens, E2 is 0.095 [0.015, 0.175], above 0 though still containing 0.05.
  - The point ordering is cap-dependent and should not be described as "nearer the random set".
  - Artifact: `explore_reader.json → truncation`.
- **a3.** Review F5: "a longer cap would raise every R^rep and could change ρ^rep in either direction".
  - Within the bank, from 2,560 to 4,096 tokens, R_1^rep is flat (0.300 → 0.305) and R_2^rep falls (0.140 → 0.090). R_3^rep (0.055 → 0.050) and R_4^rep (0.155 → 0.150) are flat. None rises by more than 0.005.
  - If both arms eventually repeat, R → 0 as the cap grows. The "raise every R^rep" half of the sentence is contradicted by the bank's own trajectory and should be dropped.
  - Artifact: `explore_reader.json → truncation`.
- **a4.** RESULTS Result 11, the Decision, and review F3 compare arms "at the same ‖ΔW‖_F" as if that matched the dose.
  - The realized perturbation is not matched. The first token at which the arm's sample departs from A0's, under the shared seed, has median 69.5 for A2, 103 for A4 and 135 for A3.
  - A2 departs earlier than A3 on 130 of 200 problems (30 later, 40 ties) and earlier than A4 on 95 (40 later).
  - So by this proxy the always-on edit is the largest realized change of the three same-norm arms, as expected for columns that are always on. The proxy measures the change in the next-token distribution on the first tokens of the answer under shared sampling noise, not the change along u on repetitive context. It still lowers repetition less than the editor's columns. Against the random arm, E2 compares a larger realized change with a smaller one.
  - The claim should say "same weight-space norm, not the same realized change" and cite this.
  - Artifact: `explore_reader.json → divergence`.
- **a5.** RESULTS Decision: "the two measurements here agree with it" (SPEC1's "not an editing lever").
  - The generation reading does not separate: ρ^rep's upper end is 0.521 to 0.533 across seeds 0 to 2, and 0.495 to 0.535 across four of the five rules whose positive control fires (0.675 under five repeats). It cannot exclude half of the editor's effect.
  - The supported wording is "do not contradict it". Only the weight-space share points the same way.
  - Artifact: `recount_reader.json → rep`, `explore_reader.json → rules`.
- **a6.** RESULTS Result 10 and review F3: "not separated" under the amendment's E1 is correct under the registered rule. It should carry its fragility:
  - With a 200-token window the interval is [0.050, 0.495], below 0.5.
  - With the 20-gram rule it is [0.018, 0.522].
  - The reading is on the line, not a clear null.
  - Artifact: `explore_reader.json → rules`.

### (b) Items that change a number or a wording

- **b1.** RESULTS Result 8: "198, 193, 198, 198 and 200 of 200 answers in A0 to A4 hit the cap inside the thinking block". A1 is **192** inside thinking. Problem 34 closed `</think>` and then hit the cap without a box. Artifact: `recount_reader.json → counts.capped_inside_think`, `checks.consistency_counts_of_200.A1.capped_and_think_closed = 1`.
- **b2.** REVIEW header: "the five answers that closed the thinking block and boxed an answer in A1 (four of them exact against the gold)". The counts are **7 boxed after closing, 6 exact** by the string rule. The seventh is `11\sqrt{2}` against `11\sqrt2`. Artifact: `metrics.json → counts.A1` (boxed 7, exact 6); `generations/A1.jsonl`, problems 40, 113, 124, 140, 141, 186, 195.
- **b3.** RESULTS Result 8: "the R_4 point (−0.010) lies below its predicted [0.00, 0.30] inside the refuted-if band". −0.010 is inside [−0.10, 0.45], the not-refuted range. It should read "inside the not-refuted range". Artifact: `GRID2.md` (R_4 row, "not refuted").
- **b4.** Ops record `2026-11-03_alwayson_edit_run.md`:
  - "879 to 963 tokens/s" should be **868 to 966**.
  - "213 to 231 s per batch" should be **212 to 231**.
  - "peak memory under 48 GB" should be **peak allocated 7.9 GB (of 47.7 GB)**.
  - Artifact: `metrics.json → batches, memory_max_allocated_gb, gpu_memory_total_gb`.
- **b5.** Figure, middle panel. The intervals are rep_0 − (paired R interval), A0 has none, and the figure does not say so. Either draw the per-arm intervals (A0 [0.605, 0.735] … A4 [0.455, 0.590], `recount_reader.json → rep.share_interval_own`) or label them. Also:
  - The x-tick labels overlap in all three panels.
  - "room floor 0.50" overprints "0.520".
  - The right panel's title should say "achieves", not "removes".
  - Regenerate after any correction.
- **b6.** RESULTS Result 12 and review F5: "the share of all 200 answers that repeat before token 2,048 is 0.41, 0.18, 0.305, 0.395 and 0.285".
  - These count answers whose first repeated 10-gram starts before token 2,048.
  - The share whose repetition is complete within the first 2,048 tokens is 0.395, 0.170, 0.290, 0.385 and 0.275.
  - Say which.
  - Artifact: `exploratory_rep_fable.json → descriptives`, `explore_reader.json → truncation.2048.share`.
- **b7.** RESULTS Decision: "about 4.4 GPU-h" for the confirmatory re-run has no banked calculation. The banked rate (873 s per 200 answers per arm) gives 3.64 h of generation for 600 × 5 answers. Artifact: `metrics.json → timing_s`.
- **b8.** RESULTS header: "about $3.3 at the on-demand price". The price ($2.24 per hour) exists only as ops prose, with no price artifact. Mark it as an estimate.
- **b9.** REVIEW §1 "read (seed 2)" column. The values are in `recount_reader.json`: identical for every count and loop interval, and for the exploratory rows R_1^rep [0.215, 0.385], R_2^rep [0.000, 0.170], R_3^rep [−0.040, 0.135], R_4^rep [0.065, 0.235], ρ^rep [0.000, 0.521], E2^rep [−0.050, 0.125]. Not filled here, because existing files are read-only for this read.

### (c) Process defects

- **c1.** Amendment 2b's two failing inputs are hard-coded booleans (`fable_edit_rep_reading.py`: `"failing_input_failed": not (0.0 >= PC_FLOOR)`). They never run through the gate code. Result 9's "the two failing inputs fail" cannot be false. The frozen verdict's positive_control and room failing inputs are also data-independent constants, but at least pass through the gate expression.
- **c2.** The `positive_base` failing input is not discriminating on this bank. The gate already fails on the real data (0.025 < 0.15), so exit 1 under the failing input demonstrates nothing about this run. Artifact: `verdict_edit.json → gates.positive_control`.
- **c3.** The detector gate has floors only: at least 1 of 8 pilot answers fires, the planted sequence fires, and a 30-token shuffle does not. A saturated rule passes it. The 5-gram rule fires on 0.965 of A0 answers and on 8 of 8 pilot A0 answers, fires on the planted sequence, and not on the shuffle. A ceiling on the pilot fire rate would have bounded over-firing, in the same way a room ceiling would have caught the cut-flag saturation (review F1). Artifact: `explore_reader.json → rules.loose_n5_t3_w100`; the check against `metrics.json → gates.detector.planted/shuffled` was run inline with `explore_reader.first_completion` (planted fires at (0, 25), shuffled does not).
- **c4.** No realized-effect audit per arm. The job recorded logit differences on the prompt only for A1 (4.03). The spec matched arms on intended ‖ΔW‖_F, and nothing in the bank measures the realized change per arm except the divergence proxy found here (a4). A per-arm logit distance on the identity prompt would have cost seconds.
- **c5.** The frozen spec §8 says the S_on columns have "median percentile 0.05 to 0.08" of output norm. `offline_fable.json → column_norm_percentile_median.S_on_64` holds 0.036 (block 15) and 0.029 (block 19). 0.056 and 0.077 are S_on's mabs-weighted shares in the same file, a different quantity. The spec carries a number its artifact does not hold.
- **c6.** One seed per batch, and the same seed across arms. Answers diverge from A0 within a median 40 to 135 tokens, so the shared seed buys almost no pairing. The batch-of-8 pilot and the batch-of-50 run diverge at token 1 to 50, which confirms that samples depend on batch composition. No batch effect is detectable (permutation p 0.12 to 0.99), so this costs nothing here. A successor should seed per problem. Artifact: `explore_reader.json → divergence, batch`.
- **c7.** The rule misses longer-period loops. The stride limit of 45 tokens skips line-level loops: A0 problem 1 loops on "Wait, let's re-calculate $h_c$" lines and is not flagged. A 200-token window raises rep_0 from 0.670 to 0.805. The spec adopted the rule verbatim, which is legitimate. Under that rule, "repetition share" means short-period repetition only. The Limits section should say so. Artifact: `explore_reader.json → rules.loose_n10_t3_w200`; sample in §1.

## 8. What was not checked

- The ids were not decoded (no tokenizer was loaded, by the rules of this read). The text-ids correspondence is checked only through counts and flags that both agree on.
- Hiraoka and Inui's paper was not opened (no downloads). The rule was implemented as the spec states it.
- S3 objects, `pg` logs and the instance record were not read, so the launch and STATUS times rest on the ops record.
