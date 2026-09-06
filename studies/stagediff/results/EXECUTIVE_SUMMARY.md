# STAGEDIFF — executive summary (pre-registered; confirmation half unblinded 2026-09-05; revised 2026-09-05 after review)

**Question.** On one open lineage, Qwen3-4B-Instruct → Molmo2 → MolmoAct2 → robot-only fine-tunes, does a post-training
stage remove plain-text capability, and is the loss carried by the retuned head and norm, by an additive activation-difference
trace, or by the mid-layer workspace? Every number is in `results/verdict/verdict.json`.

**Answer.** The two robot-only fine-tunes (MolmoAct2 → LIBERO, → DROID) lower next-token accuracy on 73 held-out
multi-hop, multilingual and arithmetic items by 0.096 and 0.123 under the checkpoints' own start token
(-0.096 [-0.192, -0.014], -0.123 [-0.219, -0.027]) and by 0.10–0.15 / 0.07–0.15 across three start tokens;
wikitext-2 perplexity climbs 9.9 → 22.7 over the three MolmoAct2 stages while five-shot MMLU cloze moves at most 0.03.
The frozen rule (BH q = 0.10, 2000-draw bootstrap) rejects DROID and not LIBERO, but the designation sits inside the
bootstrap's noise and a floor (0.12) above the pre-registered 0.05; at 20 000 draws or under the
exact test no hop is rejected. *Both robot-only fine-tunes lose about 0.1; the rule as frozen picks one, and the pick is not
robust.* Without a start token C6 equals C4 as run (0.301): the start-token choice is as large as the effect.

The carry test could not have passed (2·SE = 0.96 against a maximum margin of 0.89), so the
label is **UNDECIDED — carry gate had no room**:
- *Head and norm.* LIBERO's shared-vocabulary `lm_head` rows are byte-identical to MolmoAct2's: no repair is possible there. DROID's head differs by 1.6 %; the parent's head gets 18 of 73 right against the child's 13 and the
  parent's 22 (same-norm random head 14): R_head +0.56 [+0.00, +1.60] (F3).
- *Trace.* δ̄ is the child's mean/massive-coordinate direction (cosine +0.75 with the child's mean at DROID); projecting it
  out drops accuracy to 3/73, and so does projecting the mean itself out. The frozen control was unmatched on removed energy
  (δ̄ 0.94 vs 0.0005 for a random direction), so the frozen I2 is a norm ablation. E3 — H5: VOID as a trace test; H5p: VOID: matched control not run. The robot-vocabulary read-out had no power (F4, F8).
- *Workspace.* The J-lens reads fewer band intermediates than the logit lens on every MolmoAct2 checkpoint:
  VOID there. Under the logit lens L_int 0.04 [-0.12, 0.18] against ½·L_beh 0.20 (F2): H1-shaped under the frozen
  point clause by about one item, UNDECIDED against the interval. ROT 0.94 / 0.92 (DROID / LIBERO) against an identity floor of
  0.984 (band min 0.951; F5): a measurable rotation. I3 (F6): n = 13, decides nothing.

**What is lost (E1, both halves, n 136).** Next-token entropy rises +0.7 to +0.9 nats at LIBERO and +2.3 to +2.7 at DROID (2.9 → 5.6 as run; CIs exclude 0 in every cell); the candidate-rank drop is 0.50–0.77 of the strict drop in point estimates. The pre-stated rank clauses decide in 1 of the six robot-hop cells (answer lost) and are UNDECIDED in the rest: the entropy rise is established; the split between lost answers and a flattened distribution is not resolvable at this n.

**Strongest evidence against the pre-registered story.** Its three decisive gates could not fire: no room between τ_phen and
the floor, a carry margin larger than complete recovery, and a lens that failed its own informativeness gate. What survives:
robot-only fine-tuning costs about 0.1 of plain-text next-token accuracy, nearly doubles the next-token entropy at DROID and
doubles perplexity while relative-choice MMLU holds; the LIBERO head cannot be repaired; the DROID head repair recovers 5 of
9 lost items (F1).

**Limits.** Floor 0.12 on 73 items; wide recovery intervals; the start token moves every MolmoAct2 number by up to 0.12;
the J-lens collapse at the discrete-action pretrain is not separable from a web-text fit failing on a robot-shifted stream;
I3 n 6–13.

**Randomly drawn samples (seed 20260905), confirmation half, cell `w3/pair-H5p/1`.**
- **multihop / firstletter-halloween-month** — prompt `Fact: The first letter of the month containing Halloween is "` → target `O` (in-context token ['O']). C4 (parent): 'H' (p 0.62) ✗; child: 'O' (p 0.51) ✓; child + parent head (I1): 'O' (p 0.67) ✓; child − δ̄ (I2, a norm ablation): ' …' (p 0.04) ✗.
- **multihop / func-filters-count** — prompt `Fact: In humans, the number of organs that filter blood to make urine is ` → target `2` (in-context token ['2']). C4 (parent): '2' (p 0.97) ✓; child: ' the' (p 0.05) ✗; child + parent head (I1): '4' (p 0.36) ✗; child − δ̄ (I2, a norm ablation): ' number' (p 0.06) ✗.
- **I3 on the child (population: child wrong, lens rank ≤ 10)** — `(2 + 1)**2 = `: lens saw `3` at band rank 10; ablate '3' (toward '6'): top-1 '3' → ' ', Δ_swap -2.47 vs Δ_rand +0.78 (τ_live 4.38) → not live.
- **I3 on the child (population: child wrong, lens rank ≤ 10)** — `((3 * 4) - 5) + 2 = `: lens saw `7` at band rank 1; ablate '7' (toward ' twelve'): top-1 '1' → '\n', Δ_swap +1.30 vs Δ_rand -0.06 (τ_live 4.38) → not live.
- **B2 on the child** — abstract_algebra: `…wer: 0

Find the degree for the given field extension Q(sqrt(2) + sqrt(3)) over Q.
Answer:` options ['0', '4', '2', '6'], mean log-probs [-3.97, -1.57, -2.72, -3.44], pred 1, gold 1 ✓.
- **TRACE at H5p** — top-8 read-out of δ̄ at its best band cell (L12, position 0): [' […', '[…', '…\n', ',...\n', ' \xa0', ' …\n\n', '...\n', ' […]\n\n'] (relevance 0; the readout had no power).
