# STAGEDIFF — executive summary (pre-registered; confirmation half unblinded 2026-09-05; revised 2026-09-05 after review)

**Question.** On one open lineage, Qwen3-4B-Instruct → Molmo2 → MolmoAct2 → robot-only fine-tunes, does a post-training
stage remove plain-text capability, and at the losing stage is the loss carried by the retuned output head and final norm,
by an additive activation-difference trace, or by the mid-layer workspace itself? Pre-registered rules; every number in
`results/verdict/verdict.json`; the verdict's own flags are printed at the top of `RESULTS.md`.

**Answer.** The two robot-only fine-tunes (MolmoAct2 → LIBERO, → DROID) lower next-token accuracy on 73 held-out
multi-hop, multilingual and arithmetic items by 0.096 and 0.123 under the checkpoints' own start token
(Δ -0.096 [-0.192, -0.014] and -0.123 [-0.219, -0.027]), and by 0.10–0.15 and 0.07–0.15 across three start
tokens; wikitext-2 perplexity climbs from 9.9 to 22.7 across the three MolmoAct2 stages while five-shot MMLU cloze
barely moves (largest 0.03). The frozen rule (BH q = 0.10 over six hops, 2000-draw bootstrap) rejects DROID and not
LIBERO, but that designation sits inside the bootstrap's noise and inside a floor (0.12 on 73 items) above the pre-registered
threshold; at 20 000 draws or under the exact test no hop is rejected. The honest sentence is *both robot-only fine-tunes lose
about 0.1; the rule as frozen picks one, and the pick is not robust.* Under no start token C6 scores 0.301 — the value of
C4 as run — so the start-token choice is as large as the effect it measures.

At those hops none of the three candidates can be said to carry the loss, because the pre-registered carry test could not
have passed: it required R − R_control ≥ 2·SE = 0.96 for the head while complete recovery yields at most 0.89.
The label is **UNDECIDED — carry gate had no room (head: 2·SE 0.96 > max margin 0.89; trace: 2·SE 3.68 > max margin 1.12)**:
- *Head and norm.* The LIBERO checkpoint keeps MolmoAct2's shared-vocabulary `lm_head` rows byte-identical (only `ln_f`
  moves, 0.45 %), so transplanting the parent head changes no answer there. The DROID head differs by 1.6 %; the parent's head
  gets 18 of 73 right against the child's 13 and the parent's 22 (a same-norm random head: 14) — R_head +0.56
  [+0.00, +1.60], the predicted point value with an interval from 0 to 1.6 (F3).
- *Trace.* The parent–child activation difference δ̄ is the child's mean/massive-coordinate direction (cosine +0.75 with the
  child's mean at DROID; position 0 carries 0.96 of its energy). Projecting it out drops accuracy to 3/73, and so does
  projecting the mean itself out (0.014); the random-difference control is orthogonal to that direction and unmatched on
  removed energy, so the frozen I2 is a norm ablation, not a trace test. E3: H5 — VOID as a trace test: δ̄'s cost is matched by directions of equal removed energy (a norm ablation); δ̄ ⊥ μ_C costs no more than random; H5p — VOID as a trace test: no energy-matched control exists in the mean family (δ̄ removes 0.94 of the child's band energy, the mean direction itself 0.88); δ̄ ⊥ μ_C (0.067) costs more than plain random directions (0.0018) — unmatched on energy; E3b decides
  The robot-vocabulary read-out had no power (0 for δ̄ and for every null) and reads only the shared prefix.
- *Workspace.* The Jacobian lens fitted with the validated harness (cosine 0.96 to the released Qwen3-4B lens) reads fewer band
  intermediates than the plain logit lens on every MolmoAct2 checkpoint at converged fit size, so the pre-registered J-lens test is
  VOID there. Under the logit lens the intermediates stay readable while the answer is lost (L_int 0.04
  [-0.12, 0.18] against ½·L_beh 0.20; F2). ROT 0.94 is floored (identity 0.984). The read-out-direction
  ablation moves the parent's answers (flip 0.41 vs 0.14 random) with n = 13 on the child side; it decides nothing.

**E1 — what is lost.** H1 (Qwen3 → Molmo2) / none: strict Δ -0.081 [-0.162, +0.000], candidate-rank Δ -0.103 [-0.176, -0.029], entropy Δ +0.300 [+0.196, +0.400] nats → **no strict loss ≥ 0.07 under this convention**. H1 (Qwen3 → Molmo2) / im_end: strict Δ -0.051 [-0.118, +0.022], candidate-rank Δ -0.059 [-0.125, +0.007], entropy Δ +0.652 [+0.532, +0.779] nats → **no strict loss ≥ 0.07 under this convention**. H1 (Qwen3 → Molmo2) / endoftext: strict Δ +0.029 [-0.044, +0.103], candidate-rank Δ -0.022 [-0.088, +0.044], entropy Δ +0.299 [+0.181, +0.413] nats → **no strict loss ≥ 0.07 under this convention**. H2 (Molmo2 → Molmo2-ER) / none: strict Δ +0.022 [-0.022, +0.066], candidate-rank Δ +0.022 [-0.037, +0.081], entropy Δ -0.181 [-0.230, -0.132] nats → **no strict loss ≥ 0.07 under this convention**. H2 (Molmo2 → Molmo2-ER) / im_end: strict Δ -0.044 [-0.096, +0.000], candidate-rank Δ -0.029 [-0.081, +0.022], entropy Δ -0.077 [-0.135, -0.022] nats → **no strict loss ≥ 0.07 under this convention**. H2 (Molmo2 → Molmo2-ER) / endoftext: strict Δ -0.029 [-0.066, +0.000], candidate-rank Δ +0.000 [-0.037, +0.037], entropy Δ -0.203 [-0.252, -0.156] nats → **no strict loss ≥ 0.07 under this convention**. H3 (Molmo2-ER → MolmoAct2-Pretrain) / none: strict Δ -0.074 [-0.147, -0.007], candidate-rank Δ -0.029 [-0.096, +0.037], entropy Δ +0.673 [+0.517, +0.841] nats → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +0.67 nats; candidate-rank drop = 0.40 of the strict drop (point)**. H3 (Molmo2-ER → MolmoAct2-Pretrain) / im_end: strict Δ -0.037 [-0.110, +0.037], candidate-rank Δ -0.022 [-0.088, +0.044], entropy Δ +0.550 [+0.401, +0.708] nats → **no strict loss ≥ 0.07 under this convention**. H3 (Molmo2-ER → MolmoAct2-Pretrain) / endoftext: strict Δ -0.044 [-0.110, +0.022], candidate-rank Δ -0.029 [-0.096, +0.037], entropy Δ +0.751 [+0.567, +0.944] nats → **no strict loss ≥ 0.07 under this convention**. H4 (Pretrain → MolmoAct2) / none: strict Δ -0.037 [-0.103, +0.029], candidate-rank Δ -0.051 [-0.110, +0.000], entropy Δ -0.136 [-0.234, -0.042] nats → **no strict loss ≥ 0.07 under this convention**. H4 (Pretrain → MolmoAct2) / im_end: strict Δ -0.074 [-0.132, -0.022], candidate-rank Δ -0.044 [-0.096, +0.007], entropy Δ +0.162 [+0.065, +0.258] nats → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +0.16 nats; candidate-rank drop = 0.60 of the strict drop (point)**. H4 (Pretrain → MolmoAct2) / endoftext: strict Δ -0.037 [-0.088, +0.015], candidate-rank Δ -0.015 [-0.059, +0.029], entropy Δ -0.220 [-0.310, -0.131] nats → **no strict loss ≥ 0.07 under this convention**. H5 (MolmoAct2 → MolmoAct2-LIBERO) / none: strict Δ -0.096 [-0.176, -0.015], candidate-rank Δ -0.074 [-0.154, +0.007], entropy Δ +0.707 [+0.532, +0.886] nats → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +0.71 nats; candidate-rank drop = 0.77 of the strict drop (point)**. H5 (MolmoAct2 → MolmoAct2-LIBERO) / im_end: strict Δ -0.118 [-0.184, -0.051], candidate-rank Δ -0.066 [-0.140, +0.007], entropy Δ +0.717 [+0.550, +0.891] nats → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +0.72 nats; candidate-rank drop = 0.56 of the strict drop (point)**. H5 (MolmoAct2 → MolmoAct2-LIBERO) / endoftext: strict Δ -0.169 [-0.250, -0.096], candidate-rank Δ -0.096 [-0.169, -0.022], entropy Δ +0.937 [+0.763, +1.117] nats → **answer lost (candidate-rank Δ ≈ strict Δ, beyond its floor)**. H5′ (MolmoAct2 → MolmoAct2-DROID) / none: strict Δ -0.074 [-0.154, +0.007], candidate-rank Δ -0.051 [-0.118, +0.015], entropy Δ +2.298 [+2.125, +2.477] nats → **no strict loss ≥ 0.07 under this convention**. H5′ (MolmoAct2 → MolmoAct2-DROID) / im_end: strict Δ -0.140 [-0.221, -0.059], candidate-rank Δ -0.088 [-0.162, -0.015], entropy Δ +2.733 [+2.550, +2.914] nats → **answer lost (candidate-rank Δ ≈ strict Δ, beyond its floor)**. H5′ (MolmoAct2 → MolmoAct2-DROID) / endoftext: strict Δ -0.147 [-0.228, -0.066], candidate-rank Δ -0.074 [-0.147, +0.000], entropy Δ +2.429 [+2.251, +2.608] nats → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +2.43 nats; candidate-rank drop = 0.50 of the strict drop (point)**.

**Strongest evidence against the pre-registered story.** Its three decisive gates could not fire: the phenomenon rule had no
room between τ_phen and its floor, the carry clause asked for more than complete recovery, and the J-lens failed its own
informativeness gate on the models that matter. What is left is a small, honest result with samples: robot-only fine-tuning
costs about 0.1 of plain-text next-token accuracy and doubles perplexity while relative-choice MMLU holds; the LIBERO head
cannot be repaired; the DROID head repair recovers 5 of 9 lost items on 73.

**Limits.** 73 strict items per half give a floor of 0.12 on the phenomenon test, above the pre-registered 0.05; the
interventions' recovery intervals are correspondingly wide; the start-token convention moves every MolmoAct2 number by up to
0.12; the J-lens collapse at the discrete-action pretrain is either workspace erosion or a web-text fit failing on a
robot-shifted stream, which this study cannot separate; I3 counts are 6–13 on the child side.

**Randomly drawn samples (seed 20260905), confirmation half, cell `w3/pair-H5p/1`.**
- **multihop / firstletter-halloween-month** — prompt `Fact: The first letter of the month containing Halloween is "` → target `O` (in-context token ['O']). C4 (parent): 'H' (p 0.62) ✗; child: 'O' (p 0.51) ✓; child + parent head (I1): 'O' (p 0.67) ✓; child − δ̄ (I2, a norm ablation): ' …' (p 0.04) ✗.
- **multihop / func-filters-count** — prompt `Fact: In humans, the number of organs that filter blood to make urine is ` → target `2` (in-context token ['2']). C4 (parent): '2' (p 0.97) ✓; child: ' the' (p 0.05) ✗; child + parent head (I1): '4' (p 0.36) ✗; child − δ̄ (I2, a norm ablation): ' number' (p 0.06) ✗.
- **I3 on the child (population: child wrong, lens rank ≤ 10)** — `(2 + 1)**2 = `: lens saw `3` at band rank 10; ablate '3' (toward '6'): top-1 '3' → ' ', Δ_swap -2.47 vs Δ_rand +0.78 (τ_live 4.38) → not live.
- **I3 on the child (population: child wrong, lens rank ≤ 10)** — `((3 * 4) - 5) + 2 = `: lens saw `7` at band rank 1; ablate '7' (toward ' twelve'): top-1 '1' → '\n', Δ_swap +1.30 vs Δ_rand -0.06 (τ_live 4.38) → not live.
- **B2 on the child** — abstract_algebra: `…wer: 0

Find the degree for the given field extension Q(sqrt(2) + sqrt(3)) over Q.
Answer:` options ['0', '4', '2', '6'], mean log-probs [-3.97, -1.57, -2.72, -3.44], pred 1, gold 1 ✓.
- **TRACE at H5p** — top-8 read-out of δ̄ at its best band cell (L12, position 0): [' […', '[…', '…\n', ',...\n', ' \xa0', ' …\n\n', '...\n', ' […]\n\n'] (relevance 0; the readout had no power).
