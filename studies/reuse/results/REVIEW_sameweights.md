# REUSE SPEC9 (the same-weights null for the shared-driver overlap) review, 2026-11-03 (Opus built the job and the verdict; Fable 5.1 coordinated and reviews)

Read-only on the bank (`sameweights/1/t15/`). Own recount `../scripts/review/fable_sameweights_recount.py` (`sameweights/recount_fable.txt`, `recount_fable_sameweights.json`; seed 1 against the verdict's seed 0): s_O, s_swap, d, the share with s_O > s_swap, the restricted read, the known number against SPEC6's sets and the room from the ceiling splits, from the npz and the items alone. Samples opened before any number (`samples/cases.json`: three cases' prompts for J, O* and a swap with their D′ sets; the first case's s_O 0.18 against swaps 0.02, 0.00, 0.02; its J token ids equal the items' and the first swap's equal its source case's J contexts; the pole's mean activation 0.199 on J against −0.002, −0.026 and 0.000 on the swaps).

**Verdict.** Every gate passes (known number against SPEC6 exactly 1.00; room 0.32; swap validity 0 against 243). W2 0.127 [0.093, 0.153] and W2f 0.133 [0.093, 0.167], both above 0.03: H_weights refuted on both sets. Four failing inputs each exit 1. Six of six §7 rows landed.

## 1. Verified, recount (seed 1) against the verdict (seed 0)

| quantity | verdict | recount |
|---|---|---|
| s_O primary; fresh | 0.140 [0.110, 0.180]; 0.160 [0.120, 0.180] | 0.140 [0.120, 0.180]; 0.160 [0.110, 0.180] |
| s_swap primary; fresh | 0.013 [0.013, 0.020]; 0.013 [0.007, 0.013] | same |
| d primary (W2); fresh (W2f) | 0.127 [0.093, 0.153]; 0.133 [0.093, 0.167] | 0.127 [0.100, 0.157]; 0.133 [0.093, 0.160] |
| share s_O > s_swap, primary; fresh | 0.866; 0.934 | 0.87; 0.93 |
| known number J; O* | 1.000; 1.000 | 1.000; 1.000 |
| halves overlap; room | 0.38; 0.32 | 0.380; 0.320 |
| restricted read, n primary; fresh | 2; 1 | 2; 1 |

## 2. Findings

**F1. The result is clean and the rule had room both ways.** The line (0.03) sat between the two-neuron 95th percentile (0.060) and zero; the observed d is four times the line on both sets with intervals clear of it; the halves' ceiling (0.38) and the two-neuron null are reproduced from the same bank; the known number against SPEC6's independent T_15 capture is exact, which also says the ranking is deterministic on this card.

**F2. The null is weak in the way §8 named.** The pole is silent on the swapped contexts (median mean activation 0.00 of its mean on J; 3 of 729 sets at a tenth), so their "drivers" are the attribution ranking of near-zero outputs, and s_swap (0.013) is low for that reason as much as any. The test refutes the objection as posed (shared weights alone give any two context sets shared drivers) and does not reach the sharper form (any two sets the pole fires on share drivers). The sharper null is same-pole contexts outside both clusters on which the pole is active, which the harvest's ranked contexts beyond the top 50 or the corpus positions above the pole's 99th percentile can supply; one more capture-only load.

**F3. S1 at T_15.** On the pole's own top contexts the two clusters' drivers overlap by 0.14 and 0.16 at the final checkpoint, above SPEC4's birth-checkpoint 0.12 (no rule attaches to the difference), with the halves at 0.38: about two fifths of what one cluster split in two shares.

**F4. Spec defects, for the next author.** (a) The swapped sets should be matched on the pole's activation; §8 named the threat and the restricted read had no cases. (b) §5's room gate wrote "halves of J" where the splits halve O*; fixed before freeze. (c) The shared-document premise of §8 was wrong for these items (none share a document under the corpus rule).

## 3. Disposition

H_weights refuted on both sets under the frozen rule; the shared-driver overlap is specific to the two clusters against this null. The activation-matched same-pole null is the next capture-only instrument (`NEXT.md` item 9).
