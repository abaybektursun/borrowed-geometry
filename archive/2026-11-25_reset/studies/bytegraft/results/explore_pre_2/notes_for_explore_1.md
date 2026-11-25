The newest measurement, from the coordinator (2026-11-10, after the scripted LoRA run m1m_lora_lr1e-4_1). Scores on smoke_7's 2,400
check items, where S scores 14.42.
- LoRA in its standard form (one rank-1 term on each of the 112 2-D body weights, PEFT's α = 32, rate 1e-4, from S with no F weights,
  the same three fits with F as the teacher) scores 32.04 on check and 35.08 on dev with 753,664 numbers.
- So at this size whole neurons lose to rank-1 terms: the 162 whole neurons of the gradient ranking reach 22.12 on check with 995,328.
- The open question you can answer is which weight matrices need a term at all: a patch with terms on a chosen subset, each with a
  reason, at fewer than 753,664 numbers and the same score is the win.
- The LoRA comparison trained its terms as fit_terms(fit_cfg, alpha=32) does, three times: fit_cfg {"max_tokens": 2500000, "seed": 0,
  "lr": 1e-4}, then {"max_tokens": 1500000, "seed": 0, "lr": 1e-4}, then {"max_tokens": 1500000, "seed": 1, "lr": 1e-4}. fit_terms()
  with no alpha trains at scale 1 and at fit's default rate 1e-5 instead.
- write_lowrank_init(tensor, reason) places on one matrix a trainable term that starts at zero change (u = 0, v drawn as the LoRA
  comparison drew it); fit_terms then trains it, and every other entry you set stays held.
- A term costs 4,096 numbers on an attention projection (q, k, v or o) and 10,240 on gate, up or down; the LoRA patch holds 64 of the
  first and 48 of the second.

---

Measured since, from the coordinator (2026-11-10). You start from S, with a cap of 1,000,000 numbers. Scores are on smoke_7's 2,400
check items unless a line names other items; S scores 14.42 there.
- At 1,000,000 numbers, scripted arms with the same three fits: the 162 neurons ranked first by rank_delta("grad") at F's values reach
  22.12 (+7.71 over S), 162 random neurons at F's values 18.08 (+3.67), and low rank from Δ's top singular components 17.42 (+3.00).
- At 8.5 million numbers the last editor's item-led patch (25.54) and the gradient ranking (26.29) tie: -0.75, interval -2.71 to 1.21.
- F's values copied onto a chosen support with no fit give nothing: no gain on check for any selector at 10^5 and 10^6 numbers in S,
  and 16.42 and 17.92 on the token-level model O against O's own 22.00; so judge every support after a fit.
- On the log-odds of the gold byte at S's first wrong byte (the 1,200 published items, the 317 F gets right), F's body MLP change alone
  gives +1.81, its attention change alone +0.06, both +3.00: build the MLP part first and the attention routing second.
- The two 8.5-million supports share 170 neurons (of 792 and 1,389) and split by task: sub_word 56.5 and spell 22.5 for the item-led
  patch against 46.5 and 14.0, spell_inverse 52.0 for the ranking against 24.5.
- A patch written for S carries to the token-level model O unchanged, since S's body equals O's by hash: the last editor's patch scores
  33.92 on O against O's 22.00.
- Unit costs in stored numbers: a neuron 6,144; a rank-1 term on a 2048 x 2048 projection 4,096, on gate, up or down 10,240; a whole
  head 1,048,832, which does not fit under this cap.

---

From the coordinator, after the last two runs (2026-11-10). A scripted run, matched_1, took the 1,389 neurons ranked first by
rank_delta("grad"), started them at F's values and ran the same three fits as the last editor run's standing commit (2.5M, 1.5M and
1.5M tokens). It scored 28.25 on dev with 8,534,014 numbers, against that commit's 27.08 with 8,537,341. On check the two differ by
-0.75 points (95% interval -2.71 to 1.21), a tie, so the earlier lead over the first editor run came from the fit budget. The two
supports share 170 neurons: the commit's 792 neurons (and 5 heads) against the ranking's 1,389. By task on check they differ:
spell_inverse 52.0 for the ranking against 24.5; sub_word 56.5 and spell 22.5 for the item-led patch against 46.5 and 14.0. At
8.5 million numbers the fit does the work, so this run is at 1,000,000 numbers, where the choice of units has to carry the score.
The notes below are the last editor's, from 8.5 million numbers; its support does not fit under this cap.

---

The earlier run's notes (explore_pre_2, 2026-11-10), as it left them: its last message, then the file it wrote to /work/NOTES_editor.md, which that run did not keep (its text is copied here from the run's record, calls 41 and 43). Its commit 3 was its standing patch; it does not fit under your cap, and you start from S.

Notes for the next editor

**Where things stand:** the last commit (commit 3, `outbox/h9_fit`) scores 27.08 on dev with 8,537,341 numbers. The earlier editor's fit scored 21.8 with 9,830,387 numbers, and S scores 15.2. On the fresh check set it scored 24.0; I never read S on that set, so I can't say how much of that is gain. Other skills are unchanged: on all 400 rows of the `guard_proxy` sample, the patch's output is byte-for-byte the same as S's (both 18.0). Full notes follow below.

| Commit | Numbers | Dev | Check | Other skills (S = 18.0) |
|---|---|---|---|---|
| 1 `h5_fit` | 9,200,894 | 27.17 | 24.0 | 17.5 |
| 2 `h7_fit` | 8,537,342 | 26.17 | 24.0 | 18.0 |
| 3 `h9_fit` (stands) | 8,537,341 | 27.08 | 24.0 | 18.0 |

Commit 3 has the same units as commit 2, fitted for longer. I chose it on my 96-item subset (30.2 vs 29.2) and the check's raw per-task average (25.0 vs 23.75). Both gaps are about one item, so within noise.

**What the patch contains:**
- **Layer 12:** heads 3 and 6, all of their weights.
- **Layer 13:** only the q and k weights of heads 4, 9 and 13.
- **MLP:** about 790 neurons in layers 4, 8, 10, 11, 13 and 14.
- **How it was built:** the units started at F's values, then the default fit ran on them, 5.5M tokens in total.

**What worked:**
- **Whole-layer patches** from F into S, on 12 items S gets wrong and F gets right, picked which layers to change.
  - No single layer flips most items, so the skill is spread across layers.
  - Attention in layer 13 moved spell:0003 from −4.0 to +0.6 and del_word:0001 from −0.2 to +4.8; layer 12 also helped.
  - On the MLP side, layers 7, 11 and 13 moved spell, layers 4 and 11 del_word, layer 10 sub_word, layer 9 ins_word.
- **Single-head patches** picked the heads.
  - Layer 12 head 6 flips sub_word:0000, and head 3 helps spell.
  - Layer 13 heads 4, 9 and 13 move spell and del_word.
- **Attention patterns** explain why only q and k were kept for layer 13. On spell:0003, S's heads 4 and 13 put 0.56–0.62 of their attention on " the" and 0.19 on the word to spell. F's put 0.41–0.53 on the word.
- **Removing groups from the fitted commit 1** showed what it relies on.
  - Dropping its 76 layer 13 neurons took the 96-item subset from 31.25 to 13.5, below S. Layer 13's MLP is the centre of the patch.
  - Dropping layers 7 and 9 cost nothing. I put them back to S and spent the numbers on layers 13 and 14, which saved about 660k numbers at the same check score.

**What fell short, and why:**
- Copying F's weights alone did nothing:
  - The whole support copied unfitted left the subset score unchanged.
  - F's layer 13 heads copied alone gave +0.02 margin over 96 items. They depend on F's earlier layers, and all the gain came from the fit.
- `rank_delta("grad")` ranks neurons by their weights, and patching the activations of its top neurons flipped no item. I used it only to choose neurons inside the layers the item reads named, so those neurons are fit support, not findings.
- Putting F's MLP activations into S often made the answer worse.
- More fitting levelled off: 2.5M tokens, then two more rounds of 1.5M, moved the subset and check by about one item.
- The letter-level tasks barely moved (swap_char 0, ins_char 1, sub_char 4, del_char 12), and F is weak there too (2–28%).

**Unexpected:**
- On spell:0003, F splits the prompt into one more segment than S does, so F's boundary predictor differs too.
- An ARC answer of "from dhe remains of arganisms" looked like the editing skill leaking into ordinary text, but S gives the same answer.

**What I'd try next:**
- Remove the layer 13 MLP units one at a time on single items, to find what the fit relies on.
- Drop the weakest groups by the removal read (layers 4 and 10) in favour of more layer 13/14 neurons.
- Test the layer 13 head q/k changes one by one, and try keeping only q and k for the layer 12 heads to save numbers.
- Aim at the tasks with the most room left: spell (F 83, us 26), del_word (77 vs 45), ins_word (73 vs 33) and swap_word (48 vs 11).

---

# Notes for the next editor (bytegraft, S->F text-editing skill)
Final commit 3 = outbox/h9_fit: 8,537,341 numbers, dev 27.08 (S 15.2; prior fit-on-1600-grad-ranked 21.8 @ 9.83M), check C 24.0 (raw task mean 25.0), guard_proxy of the sibling h7_fit = S (18.0).
## What I did
1. Per-layer whole-MLP and whole-attention patch sweeps (F->S activations) on 12 S-wrong/F-right items (del/sub/ins/swap_word, spell, contains_word).
   No single layer flips most items; the skill is spread out. Biggest moves: attention L13 (spell:0003 -4.0->+0.6, del_word:0001 -0.2->+4.8), attention L12;
   MLP L7, L11, L13 for spell, L4/L11 for del_word, L10 for sub_word, L9 for ins_word. contains_word: nothing single-layer moves it. Patching F's MLP activations often HURTS (incompatible with S's residual).
2. Single-head patches at L12/L13: L12h3 (spell), L12h6 (sub_word flip, ins_word), L13h4, h13 (spell, del_word), L13h9 (del_word).
   head_pattern on spell:0003: S's L13h4/h13 read ' the' (sink, 0.56-0.62) and the target word only 0.19; F's read the target word 0.41-0.53. => q/k difference.
   UNEXPECTED: F parses the prompt into one more patch than S (row 75 vs 74) on spell:0003: the boundary predictor differs too.
3. head_copy_effect on 96 items: L12h3 +0.11 margin, L12h3+h6 +0.17; L13 h4,h9,h13 copied +0.02 only: F's L13 head output needs F's upstream residual; copying it alone does nothing.
4. rank_delta("grad") on my 36 S-wrong/F-right subset items; activation patches of the ranked neurons per layer did NOT flip items (weight-gradient ranking != activation leads). Used it only to pick neurons inside the layers the item sweeps named.
5. Copy-only start (heads + 900 neurons at F values) changed nothing on 96 items; fitting (core fit, 2.5M tokens) on that support gave 31.3 on 96 items, dev 27.17 (commit 1).
6. ablate() on the fitted patch, 96 items: removing the 76 L13 neurons -> 13.5 (below S!), L11 -> 27.1, L8 -> 28.1, L12 attn/L13 qk/L4 -> 29.2, L10 -> 30.2, L7 and L9 -> 31.25 (no loss).
   So L13 MLP is the hub in the fitted patch, and the rest is harmful without it. Reverted L7/L9 and added L13/L14 neurons, refit -> fewer numbers, same check.
## Fell short / open
- char tasks (ins/sub/swap_char, del_char) barely move; F is weak there too (2-28%).
- swap_word (F 48, us 11), spell (F 83, us 26), del_word (77 vs 45), ins_word (73 vs 33) leave the most room.
- A guard_proxy read on commit 1 showed arc output 'from dhe remains of arganisms' (letter swaps in ordinary text); check whether S does that too.
## Next
- L13 MLP carries the fit: try more L13/L14 neurons with fewer elsewhere (drop L4/L10, the weakest by ablation), and ablate per-neuron inside L13 with ablate_effect on items.
- Try only q,k of L12 heads (cheaper) and ablate the L13 head q/k ops individually.
- Fit length: 2.5M then +1.5M+1.5M: subset/check flat to slightly up; saturating.

## Resolved after commit 3
- guard_proxy: commit 3 (h9_fit) generates byte-identical output to S on all 400 guard sample rows (C 18.0 = 18.0).
  The garbled 'from dhe remains of arganisms' is S's own output, not leakage from the patch. Commit 1's 17.5 was a lambada difference (53 vs 55).
