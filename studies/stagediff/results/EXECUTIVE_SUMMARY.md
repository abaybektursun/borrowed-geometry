# STAGEDIFF — executive summary (pre-registered; confirmation half unblinded 2026-09-05T05:34Z)

**Question.** On one open lineage, Qwen3-4B-Instruct → Molmo2 → MolmoAct2 → robot-only fine-tunes, does a post-training
stage remove plain-text capability, and at the losing stage is the loss carried by the retuned output head and final norm,
by an additive activation-difference trace, or by the mid-layer workspace itself? Pre-registered rules; 24 GPU cells; every
number in `results/verdict/verdict.json`.

**Answer.** One stage loses under the frozen rule: the robot-only DROID fine-tune (MolmoAct2 → MolmoAct2-DROID), where
next-token accuracy on 73 held-out multi-hop, multilingual and arithmetic items falls from 0.301 to 0.178
(Δ -0.123 [-0.219, -0.027], BH q = 0.10 over six hops). The LIBERO fine-tune loses a similar amount
(-0.096 [-0.192, -0.014]) but misses the multiplicity cut. Five-shot MMLU cloze barely moves at any hop
(largest −0.03) while wikitext-2 perplexity climbs from 9.9 to 22.7 across the three MolmoAct2 stages (F1).

At the losing stage none of the three candidates carries the loss under the pre-registered tests, so the pre-registered
label is **distributed**:
- *Head and norm.* The LIBERO checkpoint keeps MolmoAct2's shared-vocabulary `lm_head` rows byte-identical (only `ln_f`
  moves, 0.45 %), so transplanting the parent head changes no answer there. The DROID head differs by 1.6 %; transplanting
  the parent's recovers R_head = +0.56 [+0.00, +1.60] against a same-norm random head control of +0.11 — the
  predicted point value, an interval that spans zero (F3).
- *Trace.* No robot-vocabulary trace is readable in the parent–child activation difference (relevance 0.00, null
  0.00); the difference decodes to elision and formatting tokens ("[…", "…"). Projecting it out does not repair the
  child — it deepens the loss (R_trace -1.11 vs -0.12 for eight norm-matched random differences; F4): the mean shift is
  load-bearing, not an inert bias term.
- *Workspace.* The Jacobian lens fitted with the validated harness (cosine 0.96 to the released Qwen3-4B lens) reads
  fewer band intermediates than the plain logit lens on every MolmoAct2 checkpoint, so the pre-registered J-lens test is
  VOID there. Under the logit lens the intermediates stay readable while the answer is lost (L_int 0.04
  [-0.12, 0.18] against ½·L_beh 0.20; F2), and the lens vectors rotate little (median cosine 0.94 in the band under either
  head, versus 0.67 at the LLM → VLM install; F5). The swap test moves the parent's answers (flip 0.41 vs 0.14 random) but
  the child's hallucination rate (0.69, n = 13) is not above the parent's (0.88, n = 8; F6).

**Strongest evidence against the pre-registered story.** The predicted head effect exists only as a wide-interval point
estimate at one of two robot hops and is impossible at the other by construction; the predicted trace is absent; the
J-lens — the instrument the design leaned on — fails its own informativeness gate on the models that matter.

**Limits.** 73 strict items per half give a floor of 0.12 on the phenomenon test, above the pre-registered 0.05; the
interventions' recovery intervals are correspondingly wide. The J-lens collapse at the discrete-action pretrain is
either workspace erosion or a web-text fit failing on a robot-shifted stream; this study cannot separate them. I3 counts
are single digits. Molmo2/MolmoAct2 run with their BOS, Qwen3 without; the ablation moves the results by < 0.03 on Qwen3.

**Randomly drawn samples (seed 20260905), confirmation half.**
- **multihop / firstletter-halloween-month** — prompt `Fact: The first letter of the month containing Halloween is "` → target `O` (in-context token ['O']). C4 (parent): 'H' (p 0.62) ✗; C6 (child): 'O' (p 0.51) ✓; C6 + C4 head (I1): 'O' (p 0.67) ✓; C6 − trace (I2): ' …' (p 0.04) ✗.
- **multihop / func-filters-count** — prompt `Fact: In humans, the number of organs that filter blood to make urine is ` → target `2` (in-context token ['2']). C4 (parent): '2' (p 0.97) ✓; C6 (child): ' the' (p 0.05) ✗; C6 + C4 head (I1): '4' (p 0.36) ✗; C6 − trace (I2): ' number' (p 0.06) ✗.
- **I3 on C6** — `Fact: The ocean on the coast of the country where Carnival is most famously celebrated is the`: lens saw `Brazil` at band rank 123; swap 'Brazil' → ' south': top-1 ' Atlantic' → ' south', Δ_swap +9.02 vs Δ_rand +1.32 (τ_live 4.38), flip True.
- **I3 on C6** — `Fact: The number of players per side in the sport invented in Springfield, Massachusetts is `: lens saw `basketball` at band rank 6220; swap ' basketball' → ' Kansas': top-1 '1' → '1', Δ_swap +1.34 vs Δ_rand +3.09 (τ_live 4.38), flip False.
- **B2 on C6** — abstract_algebra: `…wer: 0

Find the degree for the given field extension Q(sqrt(2) + sqrt(3)) over Q.
Answer:` options ['0', '4', '2', '6'], mean log-probs [-3.97, -1.57, -2.72, -3.44], pred 1, gold 1 ✓.
- **TRACE at H5′** — top-8 read-out of δ̄ at its best band cell (L12, position 0): [' […', '[…', '…\n', ',...\n', ' \xa0', ' …\n\n', '...\n', ' […]\n\n'].
