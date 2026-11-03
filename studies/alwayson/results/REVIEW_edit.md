# ALWAYSON SPEC2 review, 2026-11-03 (Opus built, Fable 5.1 coordinated and reviews)

Read-only on the bank `edit/1/`. Own recount `../scripts/review/fable_edit_recount.py` (output `edit/recount_fable.txt`, seed 1): the rep and cut flags recomputed from each answer's ids, text and token count by code that shares nothing with `infra/pg/alwayson_edit.py`, the loop shares, R_a, ρ and E2 with their bootstrap; it refuses E1 when the positive control or the room gate fails, as it did here. The exploratory reading `../scripts/review/fable_edit_rep_reading.py` (output `edit/exploratory_rep_fable.json`; seeds 0 and 1) applies amendment 2b. Samples: `edit/1/samples/pilot.jsonl` (40 rows, opened at 09:05Z before the full run's numbers) and, before any number of the full run, two problems through all five arms from `generations/` (the templated problem ending in the opened thinking block; coherent step-by-step reasoning drifting into repeated "Wait, …" lines; every one of the ten answers at the cap inside the thinking block) and the five answers that closed the thinking block and boxed an answer in A1 (four of them exact against the gold). The job's `metrics.json` records the prompt rule, the chat template's hash and its tail with thinking on, the generation config with every sampling setting absent, the per-batch seeds (1000, 1050, 1100, 1150) and the arms' tensors' hashes.

**Verdict.** Seven of eight gates pass on the real checkpoint and every failing input fails. The positive control fails (R_1 0.025 [0.000, 0.050] against 0.15) because the frozen loop flag is saturated at the 4,096-token cap in every arm, so E1 and E2 are "not read" (exit 4). The exploratory rep-only reading registered before the full-run numbers reads (R_1^rep 0.305, rep_0 0.67) and lands "not separated" on both lines: ρ^rep 0.295 [0.000, 0.532] against 0.5; R_2^rep − R_3^rep 0.040 [−0.050, 0.130] against 0.05. Of §7's seven rows one is refuted (L_1), two points lie outside their predicted intervals without crossing the refuted-if band (L_0, R_4), two are filled under a failed positive control (ρ, E2), and two land (R_2, GPU hours). Of the amendment's three predictions two land and R_1^rep lies just above its range.

## 1. Verified, recount against `edit/verdict_edit.json`

| quantity | verdict (seed 0) | recount (seed 1) | read (seed 2) |
|---|---|---|---|
| n per arm; distinct; in order | 200; 200; yes, each arm | same | |
| rep count A0..A4 | 134, 73, 116, 124, 104 | same, flags agree 1,000 of 1,000 | |
| cut count A0..A4 | 198, 193, 198, 198, 200 | same | |
| L_0..L_4 | 0.990, 0.965, 0.990, 0.990, 1.000 | same | |
| R_1; R_2; R_3; R_4 | 0.025 [0.000, 0.050]; 0.000 [−0.015, 0.015]; 0.000 [−0.020, 0.020]; −0.010 [−0.025, 0.000] | E1 refused (positive control) | |
| boxed; think closed; exact A0..A4 | 2, 7, 2, 2, 0; 2, 8, 2, 2, 0; 2, 6, 2, 2, 0 | boxed same | |
| ‖ΔW‖_F A1; A2 = A3 = A4 (blocks 15; 19) | 1.7489; 1.3988; 0.4031; 0.4942 | — (weights not reloaded) | |
| strengths A3; A4 (blocks 15; 19) | 6.613, 5.064; 1.383, 2.120 | — | |
| known number (hash equality base and A1, both blocks); failing input | true; other hashes | — | |
| identity forward after restore; failing input | 0.0 (10 of 10); 4.03 | — | |
| rep_0..rep_4 (exploratory) | — | 0.670, 0.365, 0.580, 0.620, 0.520 | |
| R_1^rep; R_2^rep; R_3^rep; R_4^rep (exploratory, seed 0 / seed 1) | — | 0.305 [0.220, 0.385] / [0.220, 0.395]; 0.090 [0.000, 0.175] / [0.005, 0.175]; 0.050 [−0.035, 0.135] / [−0.035, 0.140]; 0.150 [0.060, 0.240] / [0.060, 0.245] | |
| ρ^rep; E2^rep (exploratory, seed 0 / seed 1) | — | 0.295 [0.000, 0.532] / [0.018, 0.533]; 0.040 [−0.050, 0.130] / [−0.050, 0.125] | |

Failing inputs (`edit/failing_input_*/`, each exit 1): `known_swapped` (the known-number gate on swapped edited columns), `restore_edited` (the restore gate on the A2 hashes), `identity_editor` (the identity gate on 4.03), `positive_base` (A1's flags replaced by A0's, R_1 = 0), `room_zeroed` (every flag 0, L_0 = 0), `detector_shuffled` (the shuffled copy in the planted sequence's place), `completeness_199` (one answer dropped).

## 2. Findings

**F1. The frozen instrument had no room: the spec's cap saturated the cut flag before the positive control could fire.** 198 of 200 base answers hit the 4,096-token cap inside the thinking block and the editor's edit moves that to 193. §7 predicted L_0 0.80 and L_1 0.45 from the editor's eval, which ran a 32,768-token cap with a presence penalty of 1.5; §8's threat row ("absolute loop shares unlike the editor's eval") named the direction and not the saturation. The room gate (L_0 ≥ 0.50) is one-sided and passed at 0.99; a ceiling (L_0 ≤ 0.95, say) would have cancelled the rules at the pilot. A spec defect, recorded for the next author.

**F2. The repetition flag reads and separates the editor's edit from the base: 0.670 to 0.365, R_1^rep 0.305 [0.220, 0.385], 77 answers lose the repetition and 16 gain it.** That is the editor's effect measured inside the first 4,096 tokens without the presence penalty; the editor's own metric is not available here. The reading is exploratory because its gates, lines and predictions were registered after the pilot (amendment 2b) and not at the freeze.

**F3. Under the amendment's lines the always-on edit is not separated from half of the editor's effect nor from a random set at the same norm; by the points it sits between them, nearer the random set.** R_2^rep 0.090 [0.000, 0.175] against R_1^rep 0.305 (ρ^rep 0.295 [0.000, 0.532]); against R_3^rep 0.050 (difference 0.040 [−0.050, 0.130]); against the editor's own columns at the same norm R_4^rep 0.150 (difference −0.060 [−0.145, 0.030]). The weight-space share measured before the freeze put S_on at the random level (1.3 and 2.0 percent of Σ(u·W)² against the random 95th percentiles 3.3 and 3.8). The two measurements agree in direction; neither interval separates. The author's expectation (H_const refuted) is not established by this run.

**F4. The editor's columns show a dose response: at 0.23 and 0.35 of the editor's norm they keep 0.49 [0.22, 0.75] of its reduction (exploratory).** R_4^rep 0.150 against R_1^rep 0.305 on the same 64 columns per block. The frozen R_4 row (−0.010 on the saturated flag) says nothing about this.

**F5. The editor's edit delays the repetition as well as preventing it (exploratory).** The median onset among flagged answers moves from token 1,817 (base) to 2,158 (editor); the share repeating before token 2,048 falls from 0.41 to 0.18. The always-on edit's onset 1,969 and share 0.305 sit between; the random columns' 1,655 and 0.395 at the base. A share read at one cap undercounts an edit that delays repetition past the cap, so a longer cap would raise every R^rep and could change ρ^rep in either direction.

**F6. Spec defects, recorded for the next author.** (a) The cap: one eighth of the editor's eval's, with no presence penalty, and §7's L_0 and L_1 points were taken from that eval anyway. (b) The room gate has no ceiling, so saturation passed it. (c) The §7 ρ and E2 rows are filled by the verdict with values computed under a failed positive control; the grid should carry "not read" there. (d) The R_4 row's text ("a quarter of the norm") stands while the matched norms are 0.23 and 0.35 of the editor's, because the verdict asserts the row text verbatim. (e) One seed per batch of 50 makes each sample depend on its batch mates. (f) The random-column control is one seed. (g) The rep rule is read on the generated ids including any text after `</think>`, which is at most 2 to 8 answers per arm here.

## 3. Disposition

The frozen rules are not read; the exploratory reading is reported beside them and decides nothing pre-registered. REUSE queue item 4 closes on this run with the sentence: the loop-direction edit on the 64 largest-background columns lowers the repetition share by 0.09 [0.00, 0.18] against the editor's 0.31 and a norm-matched random set's 0.05; not separated under the registered exploratory lines; consistent with the weight-space share at the random level. The confirmatory re-run (REUSE `NEXT.md`, successor item) is designed and not launched. The read column above is filled by the different-model read `edit/read/READ_edit.md`.
