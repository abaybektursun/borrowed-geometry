# REUSE SPEC10 (the newer task's dependence on the older task's drivers against the pole's other clusters') review, 2026-11-03 (Opus built the job and the verdict; Fable 5.1 coordinated and reviews)

Read-only on the bank (`sharedinputs/1/t15/`). Own recount `../scripts/review/fable_sharedinputs_recount.py` (`sharedinputs/recount_fable.txt`, `recount_fable_sharedinputs.json`; seed 1 against the verdict's seed 0): job falls from the npz, I_O and I_K, d, X1 and X1f with a bootstrap over neurons, the cancel rule at this load, K's own fall, the reverse arm, the known number against SPEC6's falls; it shares no code with `verdict_sharedinputs.py`. Samples opened before any number (`samples/cases.json`: three cases' sets; `samples/arms.jsonl`: 726 arm rows with every context's prompt, marked token, clean and ablated activation and the five largest ablated attributions; the first case's own arm falls 0.36 on 11 contexts of real text ending at the marked token).

**Verdict.** Every gate passes (the known number against SPEC6 exactly 0; K validity 0 against 107; own′ 0.508 and 0.480; no case cancelled). X1 (primary) 0.028 [0.002, 0.104], not separated; X1f (fresh, deciding) −0.046 [−0.091, 0.030], H_old refuted: the dependence is shared. Five failing inputs each exit 1. Six of six §7 rows landed.

## 1. Verified, recount (seed 1) against the verdict (seed 0)

| quantity | verdict | recount |
|---|---|---|
| I_O primary; fresh | 0.242 [0.198, 0.333]; 0.255 [0.156, 0.363] | 0.242 [0.198, 0.333]; 0.255 [0.157, 0.363] |
| I_K primary; fresh | 0.242 [0.149, 0.353]; 0.332 [0.168, 0.433] | 0.242 [0.156, 0.353]; 0.332 [0.187, 0.433] |
| d primary (X1); fresh (X1f) | 0.028 [0.002, 0.104]; −0.046 [−0.091, 0.030] | 0.028 [0.002, 0.104]; −0.046 [−0.087, 0.030] |
| share I_O > I_K primary; fresh | 0.609; 0.442 | 0.61; 0.44 |
| K's own fall; reverse fall, primary | 0.514; 0.109 | 0.514; 0.109 |
| known number against SPEC6 | 0.0 | 0.0000 |

## 2. Findings

**F1. The dependence is shared across the neuron's clusters, by the deciding rule.** On the fresh set the new cluster's dependence on the pole's other clusters' drivers (0.332) exceeds its dependence on the old cluster's (0.255), and the paired difference's interval lies below the 0.05 line; on the primary set the two are equal (0.242 and 0.242) and the difference (0.028 [0.002, 0.104]) is not separated. The reverse arm shows the symmetry: replacing J's drivers lowers the pole on K by 0.23 and 0.33 of K's own fall. K is a real cluster (its own fall 0.51 and 0.47, like J's). So the ablation ratio the program has reported since SPEC1 as "the newer task runs through the older task's inputs" measures a neuron-level property: its clusters' top drivers are shared pairwise, and ablating any cluster's drivers lowers the pole on any other cluster by about a quarter of its own fall.

**F2. What the headline can say.** With SPEC9's read (driver overlap 0.14 with O* and 0.125 with the other clusters) and this result (dependence 0.24 on O*'s drivers and 0.24 to 0.33 on the other clusters'), the two-cluster framing of SPEC1 to SPEC4 was the special case of a general one; the two-neuron null (0.065) still bounds the generic term, and the halves' ceiling (0.65 to 0.67 for the ratio) the upper end. The old–new pairing was never tested against a same-neuron third cluster until now; the program's earlier write-ups did not claim the pairing was tested, but their headline sentence implied it.

**F3. Spec defects, for the next author.** (a) The birth checkpoints were not read with K; the shared-dependence claim is at T_15. (b) Most K are siblings (share the case's O*), so "other cluster" mostly means "the pole's third cluster born later than O*"; the sibling split is flat. (c) The line 0.05 was set on earlier distinctions; a null of its own (the paired difference between two K of the same case, where two exist) was available and not pre-registered.

## 3. Disposition

H_old refuted on the deciding set; the headline is restated as "a neuron's tasks run through shared inputs" (`POST_full.md`). No further ablation is queued: the remaining questions (the birth checkpoints with K; a per-case null for the difference) are refinements of a settled reading.
