# BUILD_NOTES_verdict (analyst-builder, branch research/mechanics-verdict from mechanics-freeze-1, 2026-11-04; SPEC §2 to §5, amendments, freeze decisions)

## What was built (`studies/mechanics/scripts/`, all `python3 -I`, offline, nothing sent)
- `verdict_mechanics.py`: the builder's bank reader and gate readers kept. Added: the frozen lines, recomputed from `signatures.npz` (E, P floor 0.2; T, U floor 0.10; F >= 3); R1 to R5; the §5 grid plus amendments 3 and 11; the exit codes 0/4/5/1/3; and `--failing-input` for 5 gates plus R1 and R3. It writes `<bank>/verdict_mechanics.json` and prints every rule line.
- `build_items.py`: the reader request set. Real sets for up to 60 neurons per family (induction, position, unexpected, layer-matched random), one pole each (the larger stats q999), ranks 0 to 11. Controls: 30 same_doc and 30 mixed, E3r's constructions, seed 6. Ids are blind and the keys are kept apart. SPEC3 Stage 1's question comes from judge_items' coherence mode and is asserted equal to E3r's manifest. `--dry-run` prints three requests. The count and the token estimate are always printed.
- `reader_verdict.py`: judge_verdict's labels and control gate (coh 0.85 on both controls). Failing input: labels permuted. It writes `labels.json`, which R5 reads, tied to the bank's families.json sha256 and the floors mode.
- `figures_mechanics.py`: one figure, four panels, each with its line or null; panel d says PENDING without labels. Run with `uv run --no-project --with matplotlib --with numpy`.
- `dryrun_fabricate_mechanics.py`: DRY RUN ONLY fixtures (paths must contain `dryrun`). (a) The real audit join's 600 labels placed on 300 tiny-bank neurons. (b) Fabricated reader answers.
- `dryrun_verdict.sh`: runs all of the above on copies of the builder's dry-run banks A, B and A_no_samples. Full stdout: `results/dryrun/verdict_dryrun_stdout.txt`. Figures: `results/dryrun/figure_mechanics_dryrun_A_{floors_bank,frozen}.png`.

## Dry run: `bash studies/mechanics/scripts/dryrun_verdict.sh <scratch>/dryrun <scratch>/mech_dry/A/bank/stats`. Printed lines verbatim; `...` marks a cut, `[...]` at a line's end is an annotation
Frozen floors on A (no tiny-model E reaches 0.2):
```
AssertionError: (4, 10, 'too few same-token-same-document candidates')
RULE R1 (H_induction): N_ind 0 above the line 0.2 (null above the line 0; E_early above it 1, its null 0); layer histogram [0, 0, 0, 0, 0, 0]; top heads (layer, head) [[1, 0], [4, 3], [2, 3], [1, 1], [1, 3], [0, 2], [3, 3], [5, 2]]; share at or after the first head's layer None -> refuted
RULE R4 (H_audit): any-flag share not understood 0.2731 [0.2068, 0.3409] (249 poles) minus understood 0.4387 [0.375, 0.5028] (351 poles) = -0.1657 [-0.2496, -0.08224], 300 neurons; per flag (not understood / understood) E 0.000/0.000, P 0.028/0.020, T 0.072/0.199, U 0.000/0.000, F 0.261/0.430, unexpected 0.000/0.000 -> refuted
EXIT 4: rules not read: R2 not read: no neuron above the E line; R3 not read: no induction neuron above the E line; R5 PENDING: no labels.json (the reader stage has not run)
```
`--floors bank` on A (the bank's own floor, E 0.0; allowed only when metrics t == "dry"; it shows that each rule can read both ways):
```
50 requests ({'real': 30, 'same_doc': 10, 'mixed': 10}); real sets by family {'induction': 10, 'position': 10, 'unexpected': 0, 'random': 10} (wanted 60 each; ...)
input 58,622 tokens (1172 mean, 1471 max per request, 2.54 chars/token; E3r billed / estimated 1.131); output 190 expected / 3000 high per request; $0.11 expected, $0.81 high, $2.06 if every reply used max_tokens 8000
GATE coh same_doc: 9 of 10 labelled coherent (1 declined), share 0.900 (line 0.85) -> pass
GATE coh mixed: 10 of 10 labelled mixed (0 declined), share 1.000 (line 0.85) -> pass
GATE coh same_doc: 4 of 10 labelled coherent (1 declined), share 0.400 (line 0.85) -> FAIL      [labels_permuted; EXIT 4, as it must]
RULE R1 (H_induction): N_ind 60 above the line 0.07242 (null above the line 1; E_early above it 60, its null 0); layer histogram [0, 22, 9, 9, 7, 13]; top heads (layer, head) [[1, 0], [4, 3], [2, 3], [1, 1], [1, 3], [0, 2], [3, 3], [5, 2]]; share at or after the first head's layer 1.0 -> holds
RULE R2 (H_reads-heads): median E_abl / E over 60 neurons 0.1312 [0.02763, 0.1853] (min E 0.07285); beside: random heads 0.7688 [0.4294, 0.8709], negative-copy heads 0.5236 [0.3084, 0.7224] -> holds
RULE R3 (H_mixed-text, repeat flag): ratio 0.7647 [0.5181, 0.939]; median repeat rate induction 0.65 [0.44, 0.78] (n 10 of the family's 10), random 0.85 [0.82, 0.88] (n 10); beside, - pole ratio 0.85 [0.6429, 1.429] -> refuted
RULE R4 (H_audit): any-flag share not understood 0.6064 [0.5333, 0.679] (249 poles) minus understood 0.6695 [0.6047, 0.732] (351 poles) = -0.06309 [-0.1464, 0.01675], 300 neurons; per flag (...) -> not separated
RULE R5 (H_mixed-text, reader): coherent share induction minus random -0.2 [-0.6, 0.2]; shares induction 0.3 [0, 0.6] (n 10), position 0.3 [0, 0.6] (n 10), unexpected none, random 0.5 [0.2, 0.8] (n 10); gate coh True -> not separated
EXIT 0: full read
RULE R1 (H_induction): N_ind 1 above the line 0.07242 (null above the line 1; ...) -> refuted                         [R1_null_swap]
RULE R3 (H_mixed-text, repeat flag): ratio 0.9861 [0.9041, 1.083]; ... -> refuted                                      [R3_flags_permuted]
```
Gates, failing inputs, completeness (the same under both floors, except R3_flags_permuted, which is NOT EXERCISED under frozen floors):
```
EXIT 4: gates ['detector'] failed; every rule cancelled                                    [bank B, no planted head]
EXIT 4: gates ['samples'] failed; every rule cancelled                                     [A_no_samples]
BANK INCOMPLETE: heads.npz absent                                                          [exit 5]
EXIT 3: failing input known_next_pole: gate known_activation failed, as it must; every rule cancelled
EXIT 4: failing input identity_one_neuron / ablation_all_heads_one_layer / detector_shuffled / samples_missing: gate ... failed, as it must  [4 runs]
```
An independent recount (scratch, from the jsonl repeat fields, the labels and the audit fixture) reproduced R1 to R5 exactly.

## Deviations and readings
1. **R1's failing input is E replaced by E′** (the repeated set swapped for set B), not "E shuffled across neurons". A shuffle permutes the same values, so N_ind cannot change and the shuffle could never fail.
2. **Any failing gate cancels every rule.** Freeze decision 15 names R1 and R2 for the detector. R3 to R5 also select neurons by E.
3. **Exit 0 needs all five rules read.** R5 PENDING and a rule with no induction neuron both exit 4.
4. **The verdict recomputes the frozen lines.** The job applies only E's floor: P, T, U have none (`mechanics_screen.py` PLAN floors {"E": 0.2}). The job's position, token and prevtoken families can therefore hold neurons under the frozen lines; build_items and R3 filter them out. The job's unexpected family is a subset of the frozen one (asserted).
5. **R2 and R3 use the top 100 neurons above the E line**, not the top 100 by E. On the real bank the two differ only when N_ind < 100. R2 reads the point median; its interval is reported.
6. **R3 uses each neuron's + pole**, the direction E measures. The − pole's ratio is reported beside it. The reader instead takes the larger-q999 pole, as instructed.
7. **Reader:** no layer bands (E3r had them). A random neuron also chosen by another family is kept (a random draw) and counted.

## Open questions
1. On the tiny bank R3 reads refuted both ways (its corpus repeats). The dry run shows R3 can refute; it never shows R3 holding.
2. On the real bank the R1 failing input reads refuted only while the floor 0.2 binds. If the null's 99.9th percentile of E′ exceeds 0.2, about 352 null neurons clear the line, R1 reads holds, and the verdict exits 1: R1 then has no room to fail, and the line needs the coordinator's decision.
